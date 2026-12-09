# fPaSST (frame-level PaSST) audio encoder with the AudioSet-strong checkpoint fpasst_strong_1.
# Adapted from fschmid56/PretrainedSED (1aa47e4): models/frame_passt/{fpasst.py,preprocess.py,fpasst_wrapper.py},
# models/prediction_wrapper.py (checkpoint key renaming) and config.py (checkpoint URL). PretrainedSED is MIT-licensed.
# Parameter names match upstream so the checkpoint loads strictly.
import torch
import torch.nn as nn
import torchaudio

from models.passt import PRETRAINED_DIR, SAMPLE_RATE, Block

WEIGHTS_URL = 'https://github.com/fschmid56/PretrainedSED/releases/download/v0.0.1/fpasst_strong_1.pt'
FPASST_SAMPLE_RATE = 16000  # fPaSST was trained on 16 kHz audio; our Clotho cache is 32 kHz
FRAMES = 250                # output tokens per 10 s window (40 ms each)


class FrameMel(nn.Module):
    """PretrainedSED's AugmentMelSTFT with FPaSSTWrapper's settings (16 kHz, 128 mels, hop 160, n_fft 512).
    During training, fmin and fmax are jittered (fmin in [0, 10) Hz, fmax = 7 kHz +- 1 kHz), as upstream."""

    def __init__(self, n_mels=128, sr=FPASST_SAMPLE_RATE, win_length=400, hopsize=160, n_fft=512,
                 fmin_aug_range=10, fmax_aug_range=2000):
        super().__init__()
        self.n_mels, self.sr, self.n_fft = n_mels, sr, n_fft
        self.win_length, self.hopsize = win_length, hopsize
        self.fmin, self.fmax = 0.0, sr // 2 - fmax_aug_range // 2
        self.fmin_aug_range, self.fmax_aug_range = fmin_aug_range, fmax_aug_range
        self.register_buffer('window', torch.hann_window(win_length, periodic=True), persistent=False)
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
        return (mel.clamp(min=1e-7).log() + 4.5) / 5.


FREQ_AUGMENT_P = 0.8  # PretrainedSED's AudioSet-strong pretraining (ex_audioset_strong.py); off in its fine-tuning


def filter_augment(mel, db_range=(-6, 6), n_band=(3, 6), min_bw=6):
    """PretrainedSED's filt_aug_ (helpers/augment.py): split the mel bins into 3-5 random bands and multiply each
    clip by a random piecewise-linear gain between -6 and +6 dB across them. mel: (B, 1, F, T). Time untouched."""
    B, _, F, _ = mel.shape
    n = torch.randint(n_band[0], n_band[1], (1,)).item()
    while F - n * min_bw + 1 < 0:
        min_bw -= 1
    edges = torch.sort(torch.randint(0, F - n * min_bw + 1, (n - 1,)))[0] + torch.arange(1, n) * min_bw
    edges = torch.cat((torch.tensor([0]), edges, torch.tensor([F]))).tolist()
    factors = torch.rand(B, n + 1, device=mel.device) * (db_range[1] - db_range[0]) + db_range[0]
    gain = torch.cat([torch.lerp(factors[:, i:i + 1], factors[:, i + 1:i + 2],
                                 torch.linspace(0, 1, edges[i + 1] - edges[i], device=mel.device))
                      for i in range(n)], dim=1)  # (B, F) in dB, linear from band edge to band edge
    return mel * (10 ** (gain / 20))[:, None, :, None]


def freq_warp(mel, freq_scale=(0.6, 1.0)):
    """PretrainedSED's RandomResizeCrop((1, 1.0), time_scale=(1.0, 1.0)): crop a random 60-100% slice of the mel
    bins (one slice for the whole batch) and stretch it back to all bins. mel: (B, 1, F, T). Time untouched."""
    F, T = mel.shape[-2:]
    h = max(1, min(F, int(torch.empty(1).uniform_(*freq_scale).item() * F)))
    i = torch.randint(0, F - h + 1, (1,)).item()
    return nn.functional.interpolate(mel[:, :, i:i + h], size=(F, T), mode='bicubic', align_corners=True)


class PatchEmbed(nn.Module):
    """One token per frame: a (128 x 2) kernel over the whole (reshaped) frequency axis."""

    def __init__(self, in_chans=16, n_mels=128, embed_dim=768):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=(n_mels, 2), stride=1, padding=(0, 1))

    def forward(self, x):
        return self.proj(x)[:, :, :, 1:]  # (B, D, 1, T)


class FPaSST(nn.Module):
    """fPaSST: a conv stem (time / 4) and frame patches spanning all frequencies, so 1 x 250 tokens per 10 s.
    No frame patchout (FPaSSTWrapper sets frame_patchout=0).

    forward(audio) takes 10 s of 32 kHz audio (like models/passt.py's PaSST) and returns (clip_embedding, tokens):
      clip_embedding: (B, 768), the mean of the 250 frame tokens. Upstream drops CLS/dist in forward and its
                      weak head reads the mean of frames (prediction_wrapper.py), so the CLS/dist tokens were
                      not trained in the strong stage.
      tokens:         (B, 250, 768), the frame tokens
    """

    def __init__(self, embed_dim=768, depth=12, num_heads=12, n_mels=128, freq_augment=False):
        super().__init__()
        self.freq_augment = freq_augment  # training only: filter_augment and freq_warp, each with FREQ_AUGMENT_P
        self.mel = FrameMel(n_mels=n_mels)
        self.act = nn.GELU()
        self.conv_in_1 = nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1)
        self.conv_in_2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.conv_in_3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.patch_embed = PatchEmbed(in_chans=16, n_mels=n_mels, embed_dim=embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.new_pos_embed = nn.Parameter(torch.zeros(1, 2, embed_dim))
        self.freq_new_pos_embed = nn.Parameter(torch.zeros(1, embed_dim, 1, 1))
        self.time_new_pos_embed = nn.Parameter(torch.zeros(1, embed_dim, 1, FRAMES))
        self.blocks = nn.Sequential(*[Block(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def load_pretrained(self):
        state = torch.hub.load_state_dict_from_url(WEIGHTS_URL, model_dir=PRETRAINED_DIR, map_location='cpu',
                                                   weights_only=True)
        # Checkpoint keys are 'model.<fpasst param>' plus the SED heads ('strong_head.*', 'weak_head.*'), unused here.
        state = {k[len('model.'):]: v for k, v in state.items() if k.startswith('model.')}
        self.load_state_dict(state)
        return self

    def forward(self, audio):
        with torch.no_grad():
            audio = torchaudio.functional.resample(audio.float(), SAMPLE_RATE, FPASST_SAMPLE_RATE)
            x = self.mel(audio)[:, None]  # (B, 1, 128, 1001)
            if self.training and self.freq_augment:
                if torch.rand(1).item() < FREQ_AUGMENT_P:
                    x = filter_augment(x)
                if torch.rand(1).item() < FREQ_AUGMENT_P:
                    x = freq_warp(x)
        n_mels = x.shape[2]
        x = self.act(self.conv_in_1(x))
        x = self.act(self.conv_in_2(x))
        x = self.act(self.conv_in_3(x))  # (B, 64, 32, 251)
        x = x.reshape(x.shape[0], x.shape[1] * x.shape[2] // n_mels, n_mels, x.shape[3])  # (B, 16, 128, 251)
        x = self.patch_embed(x)[..., :FRAMES]  # (B, D, 1, 250), upstream cuts to the position embedding's length
        x = x + self.time_new_pos_embed[..., :x.shape[-1]] + self.freq_new_pos_embed

        B = x.shape[0]
        x = x.flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(B, -1, -1) + self.new_pos_embed[:, :1]
        dist = self.dist_token.expand(B, -1, -1) + self.new_pos_embed[:, 1:]
        x = self.norm(self.blocks(torch.cat([cls, dist, x], dim=1)))[:, 2:]
        return x.mean(1), x
