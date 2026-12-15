"""ESC-50 loading, caching and fold splits.

All clips are 5 s mono at 44.1 kHz. We resample once to 16 kHz (what the
pretrained AST expects, and plenty for environmental sounds) and cache the
whole dataset as one tensor so every experiment loads in a second.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.functional as AF
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
ESC_DIR = ROOT / "data" / "ESC-50-master"
CACHE = ROOT / "data" / "esc50_16k.pt"
SR = 16_000
CLIP_SECONDS = 5
N_SAMPLES = SR * CLIP_SECONDS
N_CLASSES = 50


def load_meta() -> pd.DataFrame:
    return pd.read_csv(ESC_DIR / "meta" / "esc50.csv")


def class_names() -> list[str]:
    m = load_meta().drop_duplicates("target").sort_values("target")
    return m["category"].tolist()


def load_wav(path, sr: int = SR) -> torch.Tensor:
    """Load any audio file as a mono float tensor at `sr`, padded/cropped to 5 s."""
    x, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = torch.from_numpy(x.mean(axis=1))
    if file_sr != sr:
        x = AF.resample(x, file_sr, sr)
    return fix_length(x)


def fix_length(x: torch.Tensor, n: int = N_SAMPLES) -> torch.Tensor:
    if x.numel() >= n:
        return x[:n]
    return torch.nn.functional.pad(x, (0, n - x.numel()))


def build_cache() -> dict:
    meta = load_meta()
    waves = torch.empty(len(meta), N_SAMPLES, dtype=torch.float16)
    for i, fn in enumerate(tqdm(meta["filename"], desc="Resampling to 16 kHz")):
        waves[i] = load_wav(ESC_DIR / "audio" / fn).half()
    data = {
        "waves": waves,
        "labels": torch.tensor(meta["target"].values),
        "folds": torch.tensor(meta["fold"].values),
        "filenames": meta["filename"].tolist(),
        "classes": class_names(),
    }
    torch.save(data, CACHE)
    return data


def load_dataset() -> dict:
    """Returns dict with waves (N, 80000) fp16, labels, folds, filenames, classes."""
    if CACHE.exists():
        return torch.load(CACHE)
    if not (ESC_DIR / "meta" / "esc50.csv").exists():
        raise FileNotFoundError("ESC-50 not found. Run: uv run python -m esc50_sound.download")
    return build_cache()


def split(data: dict, test_fold: int, val_fold: int | None = None):
    """Index arrays for train / (val) / test following the official 5 folds.

    ESC-50 folds keep clips cut from the same source recording together,
    so the folds must be respected to avoid leakage.
    """
    folds = data["folds"].numpy()
    test = np.where(folds == test_fold)[0]
    if val_fold is None:
        return np.where(folds != test_fold)[0], test
    val = np.where(folds == val_fold)[0]
    train = np.where((folds != test_fold) & (folds != val_fold))[0]
    return train, val, test


if __name__ == "__main__":
    d = load_dataset()
    print(d["waves"].shape, d["labels"].shape, len(d["classes"]), d["classes"][:5])
