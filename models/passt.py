# PaSST audio encoder, trimmed to the one variant we use (passt_s_p16_s16_128_ap468).
# Adapted from references/salsa (983b450): models/audio/passt.py and
# models/audio/external/hear21passt/hear21passt/models/{passt.py,preprocess.py}.
# Parameter names match the original so pretrained and salsa checkpoints load unchanged.
import os

import torch
import torch.nn as nn
import torchaudio

WEIGHTS_URL = 'https://github.com/kkoutini/PaSST/releases/download/v0.0.2-audioset/passt-s-f128-p16-s16-ap.468.pt'
SAMPLE_RATE = 32000
# downloaded pretrained weights (PaSST, RoBERTa) are kept in the repo, not in ~/.cache
PRETRAINED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'checkpoints', 'pretrained')


class MelSpectrogram(nn.Module):
    """Log-mel input for PaSST. During training, fmin and fmax are jittered (as in salsa)."""

    def __init__(self, n_mels=128, sr=SAMPLE_RATE, win_length=800, hopsize=320, n_fft=1024,
                 fmin=0.0, fmin_aug_range=10, fmax_aug_range=2000):
        super().__init__()
        self.n_mels, self.sr, self.n_fft = n_mels, sr, n_fft
        self.win_length, self.hopsize = win_length, hopsize
        self.fmin = fmin
        self.fmax = sr // 2 - fmax_aug_range // 2
        self.fmin_aug_range, self.fmax_aug_range = fmin_aug_range, fmax_aug_range
        self.register_buffer('window', torch.hann_window(win_length, periodic=False), persistent=False)
        self.register_buffer('preemphasis', torch.as_tensor([[[-.97, 1]]]), persistent=False)

    def forward(self, x):
        x = nn.functional.conv1d(x.unsqueeze(1), self.preemphasis).squeeze(1)
        x = torch.stft(x, self.n_fft, hop_length=self.hopsize, win_length=self.win_length, center=True,
                       normalized=False, window=self.window, return_complex=True).abs() ** 2
        fmin, fmax = self.fmin, self.fmax
        if self.training:
            fmin = fmin + torch.randint(self.fmin_aug_range, (1,)).item()
            fmax = fmax + self.fmax_aug_range // 2 - torch.randint(self.fmax_aug_range, (1,)).item()
        mel_basis, _ = torchaudio.compliance.kaldi.get_mel_banks(
            self.n_mels, self.n_fft, self.sr, fmin, fmax, vtln_low=100.0, vtln_high=-500., vtln_warp_factor=1.0)
        mel_basis = nn.functional.pad(mel_basis, (0, 1)).to(x.device)
        with torch.autocast(device_type=x.device.type, enabled=False):
            mel = torch.matmul(mel_basis, x.float())
        return ((mel + 1e-5).log() + 4.5) / 5.


class PatchEmbed(nn.Module):
    def __init__(self, img_size, patch_size=16, embed_dim=768):
        super().__init__()
        self.grid_size = (img_size[0] // patch_size, img_size[1] // patch_size)
        self.proj = nn.Conv2d(1, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x)


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        x = nn.functional.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, dim * 4)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class PaSST(nn.Module):
    """PaSST-S with 16x16 patches, no overlap: 8 freq x 62 time tokens per 10 s window.

    forward(audio) returns (clip_embedding, tokens, kept):
      clip_embedding: (B, 768), the mean of the CLS and distillation tokens
      tokens:         (B, 8, 62, 768), the patch token grid; patches dropped by patchout are zeros
      kept:           (8, 62) bool, False where patchout dropped the patch (all True in eval)
    """

    def __init__(self, s_patchout_t=15, s_patchout_f=2, img_size=(128, 1000), embed_dim=768, depth=12,
                 num_heads=12, num_classes=527):
        super().__init__()
        self.mel = MelSpectrogram()
        self.s_patchout_t, self.s_patchout_f = s_patchout_t, s_patchout_f
        self.patch_embed = PatchEmbed(img_size, embed_dim=embed_dim)
        f, t = self.patch_embed.grid_size
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.new_pos_embed = nn.Parameter(torch.zeros(1, 2, embed_dim))
        self.freq_new_pos_embed = nn.Parameter(torch.zeros(1, embed_dim, f, 1))
        self.time_new_pos_embed = nn.Parameter(torch.zeros(1, embed_dim, 1, t))
        self.blocks = nn.Sequential(*[Block(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        # AudioSet classifier heads: unused, kept so pretrained weights load strictly.
        self.head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, num_classes))
        self.head_dist = nn.Linear(embed_dim, num_classes)

    def load_pretrained(self):
        state = torch.hub.load_state_dict_from_url(WEIGHTS_URL, model_dir=PRETRAINED_DIR, map_location='cpu')
        self.load_state_dict(state)
        return self

    def forward(self, audio):
        with torch.no_grad():
            x = self.mel(audio)[:, None]
        x = self.patch_embed(x)  # (B, D, F, T)
        x = x + self.time_new_pos_embed[:, :, :, :x.shape[-1]] + self.freq_new_pos_embed
        full_f, full_t = x.shape[2], x.shape[3]
        keep_f, keep_t = torch.arange(full_f), torch.arange(full_t)

        # structured patchout (training only)
        if self.training and self.s_patchout_t:
            keep_t = torch.randperm(full_t)[:full_t - self.s_patchout_t].sort().values
            x = x[:, :, :, keep_t]
        if self.training and self.s_patchout_f:
            keep_f = torch.randperm(full_f)[:full_f - self.s_patchout_f].sort().values
            x = x[:, :, keep_f, :]

        B, D, F, T = x.shape
        x = x.flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(B, -1, -1) + self.new_pos_embed[:, :1]
        dist = self.dist_token.expand(B, -1, -1) + self.new_pos_embed[:, 1:]
        x = self.norm(self.blocks(torch.cat([cls, dist, x], dim=1)))

        clip_embedding = (x[:, 0] + x[:, 1]) / 2
        # put the kept patches back at their original (freq, time) positions
        keep_f, keep_t = keep_f.to(x.device), keep_t.to(x.device)
        tokens = x.new_zeros(B, full_f, full_t, D)
        tokens[:, keep_f[:, None], keep_t[None]] = x[:, 2:].reshape(B, F, T, D)
        kept = torch.zeros(full_f, full_t, dtype=torch.bool, device=x.device)
        kept[keep_f[:, None], keep_t[None]] = True
        return clip_embedding, tokens, kept
