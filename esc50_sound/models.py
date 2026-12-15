"""Models: a log-mel front end + CNN trained from scratch, and a wrapper around
the pretrained Audio Spectrogram Transformer (AST)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T

from .data import N_CLASSES, SR


class LogMel(nn.Module):
    """Waveform (B, N) -> log-mel spectrogram (B, 1, n_mels, frames).
    25 ms window / 10 ms hop at 16 kHz -> 501 frames for a 5 s clip."""

    def __init__(self, n_mels: int = 128):
        super().__init__()
        self.mel = T.MelSpectrogram(sample_rate=SR, n_fft=1024, win_length=400, hop_length=160,
                                    f_min=20, f_max=SR // 2, n_mels=n_mels, power=2.0)

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        return torch.log(self.mel(wave) + 1e-6).unsqueeze(1)


class SpecAugment(nn.Module):
    """Random frequency and time masks, independent per example (train only)."""

    def __init__(self, freq_mask: int = 24, time_mask: int = 80, n_masks: int = 2):
        super().__init__()
        self.masks = nn.Sequential(*[m for _ in range(n_masks) for m in (
            T.FrequencyMasking(freq_mask, iid_masks=True), T.TimeMasking(time_mask, iid_masks=True))])

    def forward(self, spec):
        return self.masks(spec) if self.training else spec


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class AudioCNN(nn.Module):
    """VGG-style CNN on log-mel spectrograms (in the spirit of PANNs CNN10).

    4 blocks of two 3x3 convs, 2x2 average pooling between blocks, then
    mean over frequency and (max + mean) over time, dropout and a linear head.
    """

    def __init__(self, n_classes: int = N_CLASSES, channels=(64, 128, 256, 512), n_mels: int = 128,
                 spec_augment: bool = False, dropout: float = 0.3):
        super().__init__()
        self.frontend = LogMel(n_mels)
        self.spec_augment = SpecAugment() if spec_augment else nn.Identity()
        self.input_bn = nn.BatchNorm2d(1)
        blocks, c_in = [], 1
        for c in channels:
            blocks.append(conv_block(c_in, c))
            c_in = c
        self.blocks = nn.ModuleList(blocks)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c_in, n_classes)

    def features(self, wave: torch.Tensor) -> torch.Tensor:
        """Last conv feature map (B, C, F', T') — used for Grad-CAM in the demo."""
        x = self.input_bn(self.spec_augment(self.frontend(wave)))
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i < len(self.blocks) - 1:
                x = F.avg_pool2d(x, 2)
        return x

    def head(self, fmap: torch.Tensor) -> torch.Tensor:
        x = fmap.mean(dim=2)                       # pool frequency -> (B, C, T)
        x = x.amax(dim=2) + x.mean(dim=2)          # pool time
        return self.fc(self.dropout(x))

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(wave))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
