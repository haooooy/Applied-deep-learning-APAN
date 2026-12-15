"""Audio Spectrogram Transformer (Gong et al., 2021), pretrained on AudioSet,
adapted to 5-second ESC-50 clips with a new 50-way head.

The checkpoint expects 1024 frames (10.24 s). As in the original AST ESC-50
recipe we use 512 frames (5.12 s) and centre-crop the time axis of the
learned positional embeddings, which halves compute.
"""

import numpy as np
import torch
import torch.nn as nn
from transformers import ASTConfig, ASTFeatureExtractor, ASTModel

from .data import N_CLASSES, SR

CHECKPOINT = "MIT/ast-finetuned-audioset-10-10-0.4593"
MAX_FRAMES = 512


def feature_extractor() -> ASTFeatureExtractor:
    return ASTFeatureExtractor.from_pretrained(CHECKPOINT, max_length=MAX_FRAMES)


def compute_features(waves: torch.Tensor, batch: int = 64) -> torch.Tensor:
    """(N, samples) 16 kHz waveforms -> (N, 512, 128) normalised log-mel fbanks."""
    fe = feature_extractor()
    out = []
    for i in range(0, len(waves), batch):
        chunk = [w.float().numpy() for w in waves[i:i + batch]]
        out.append(fe(chunk, sampling_rate=SR, return_tensors="pt")["input_values"])
    return torch.cat(out)


def load_backbone(max_frames: int = MAX_FRAMES) -> ASTModel:
    """Pretrained AST encoder with positional embeddings cropped to `max_frames`."""
    full = ASTModel.from_pretrained(CHECKPOINT)
    cfg = ASTConfig.from_pretrained(CHECKPOINT, max_length=max_frames)
    model = ASTModel(cfg)
    f_full, t_full = full.embeddings.get_shape(full.config)
    f_new, t_new = model.embeddings.get_shape(cfg)
    state = full.state_dict()
    pos = state["embeddings.position_embeddings"]           # (1, 2 + f*t, d)
    cls, grid = pos[:, :2], pos[:, 2:].reshape(1, f_full, t_full, -1)
    start = t_full // 2 - t_new // 2
    grid = grid[:, :, start:start + t_new]
    state["embeddings.position_embeddings"] = torch.cat([cls, grid.reshape(1, f_new * t_new, -1)], 1)
    model.load_state_dict(state)
    return model


class ASTClassifier(nn.Module):
    def __init__(self, n_classes: int = N_CLASSES, backbone: ASTModel | None = None):
        super().__init__()
        self.backbone = backbone if backbone is not None else load_backbone()
        d = self.backbone.config.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_classes))

    def embed(self, feats: torch.Tensor) -> torch.Tensor:
        """(B, 512, 128) fbanks -> (B, 768) pooled [CLS]+[DIST] embedding."""
        return self.backbone(input_values=feats).pooler_output

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(feats))


def predict_waves(model: ASTClassifier, waves: list[np.ndarray], dev) -> torch.Tensor:
    """Convenience for the demo: raw 16 kHz waveforms -> class probabilities."""
    fe = feature_extractor()
    x = fe(waves, sampling_rate=SR, return_tensors="pt")["input_values"].to(dev)
    with torch.no_grad():
        return model.eval()(x).softmax(-1).cpu()
