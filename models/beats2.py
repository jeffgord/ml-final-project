"""Faster BEATs Iter3 encoder for models/beats2_dual.py and models/beats2_cross.py. Same weights and, in eval, the
same outputs as models/beats.py's BeatsEncoder, but:
- attention runs through F.scaled_dot_product_attention (fused kernel), with BEATs' gated relative position bias and
  the padding mask passed as an additive mask, instead of the vendored fairseq bmm / float softmax code;
- GELU runs in the autocast dtype instead of being upcast to float32 (which also kept a float32 copy of every
  3072-wide hidden layer for backward);
- all windows of a batch go through the encoder in one call, recomputing activations in backward only for the first
  RECOMPUTE_LAYERS transformer layers (the old encoder recomputed all of them, in chunks of 4 windows).

`python -m models.beats2` (on a GPU, with the real weights) times a training step of the old and new encoder at batch
64 and prints peak memory, to choose RECOMPUTE_LAYERS: each recomputed layer saves ~1/12 of the encoder's activation
memory for ~3% more compute."""
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from models.beats import WINDOW_SAMPLES, BeatsEncoder
from models.beats_backbone.backbone import MultiheadAttention

RECOMPUTE_LAYERS = 8  # fastest on an L40S: 1.57 s/step, 21.3 GB (benchmark, Dec 10; see docs/models/beats.md)


class FastAttention(MultiheadAttention):
    """Drop-in for the vendored self-attention (same parameters), covering the options BEATs Iter3 uses: self-attention
    with relative position bias, optionally gated (gru_rel_pos), and a key padding mask."""

    def forward(self, query, key=None, value=None, key_padding_mask=None, need_weights=False, attn_mask=None,
                position_bias=None):
        L, B, D = query.shape
        H, d = self.num_heads, self.head_dim
        q, k, v = (proj(query).view(L, B, H, d).permute(1, 2, 0, 3) for proj in (self.q_proj, self.k_proj, self.v_proj))
        if position_bias is None:  # computed by the first layer, then passed on to the others
            position_bias = self.compute_bias(L, L)  # (H, L, L)
        bias = position_bias
        if self.gru_rel_pos:
            gate_a, gate_b = torch.sigmoid(self.grep_linear(q).view(B, H, L, 2, 4).sum(-1)).chunk(2, dim=-1)
            bias = (gate_a * (gate_b * self.grep_a - 1.0) + 2.0) * bias  # (B, H, L, L)
        if key_padding_mask is not None:
            bias = bias.masked_fill(key_padding_mask[:, None, None, :], float('-inf'))
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype),
                                           dropout_p=self.dropout_module.p if self.training else 0.0)
        return self.out_proj(x.permute(2, 0, 1, 3).reshape(L, B, D)), None, position_bias


def use_fast_layers(beats):
    """Switches a vendored BEATs model's attention and GELU to the faster versions, keeping its weights."""
    for layer in beats.encoder.layers:
        assert layer.self_attn.has_relative_attention_bias and layer.self_attn.bias_k is None
        layer.self_attn.__class__ = FastAttention
        layer.activation_fn = F.gelu
    return beats


def recompute_first_layers(beats, n):
    """Recompute the first n transformer layers' activations in backward instead of storing them."""
    for layer in beats.encoder.layers[:n]:
        def forward(*args, _forward=layer.forward, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(_forward, *args, use_reentrant=False, **kwargs)
            return _forward(*args, **kwargs)
        layer.forward = forward


class Beats2Encoder(BeatsEncoder):
    def __init__(self, recompute_layers=RECOMPUTE_LAYERS):
        super().__init__()
        use_fast_layers(self.model)
        recompute_first_layers(self.model, recompute_layers)

    def forward(self, audio, audio_length, fine=False):
        windows = audio.unfold(1, WINDOW_SAMPLES, WINDOW_SAMPLES)
        offsets = torch.arange(windows.size(1), device=audio.device) * WINDOW_SAMPLES
        lengths = ((audio_length * audio.size(1)).round().long()[:, None] - offsets).clamp(0, WINDOW_SAMPLES)
        valid = lengths > 0
        tokens = self.pool_windows(windows[valid], lengths[valid], fine)  # all windows at once
        out = tokens.new_zeros((*lengths.shape, *tokens.shape[1:]))
        out[valid] = tokens
        return out, lengths


def benchmark(n_clips=64, steps=3):
    """Training-step time (forward + backward, bfloat16) and peak memory of the BEATs encoder alone, with fine tokens,
    at recipe 1's batch size. RoBERTa, the head and AdamW state add roughly 7 GB on top in real training."""
    torch.manual_seed(0)
    audio = torch.randn(n_clips, 3 * WINDOW_SAMPLES, device='cuda') * 0.1
    length = torch.rand(n_clips, device='cuda') * 0.5 + 0.5  # 15-30 s, like Clotho
    print(f'{torch.cuda.get_device_name()}, {n_clips} clips', flush=True)
    for name, make in [('old (models/beats.py)', BeatsEncoder)] + [
            (f'new, recompute {k} layers', lambda k=k: Beats2Encoder(k)) for k in (0, 4, 8, 12)]:
        encoder = make().cuda().train()
        torch.cuda.reset_peak_memory_stats()
        try:
            times = []
            for _ in range(steps):
                torch.cuda.synchronize(); start = time.time()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out = encoder(audio, length, fine=True)[0]
                out.float().square().mean().backward()
                torch.cuda.synchronize(); times.append(time.time() - start)
                encoder.zero_grad(set_to_none=True)
            print(f'{name}: {min(times[1:]):.2f} s/step, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB',
                  flush=True)
        except torch.OutOfMemoryError:
            print(f'{name}: out of memory', flush=True)
        del encoder
        torch.cuda.empty_cache()


if __name__ == '__main__':
    benchmark()
