"""Shared helpers: device selection, seeding, result logging."""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_result(name: str, config: dict, fold_acc: dict, preds: dict | None = None,
                history: dict | None = None) -> Path:
    """Write results/<name>.json: config, per-fold accuracy, mean/std, optional
    test-set predictions {clip_index: [true, pred]} and training curves."""
    RESULTS.mkdir(exist_ok=True)
    accs = list(fold_acc.values())
    out = {
        "name": name,
        "config": config,
        "fold_acc": fold_acc,
        "mean_acc": float(np.mean(accs)),
        "std_acc": float(np.std(accs)),
        "timestamp": time.strftime("%Y-%m-%d %H:%M"),
    }
    if preds is not None:
        out["preds"] = preds
    if history is not None:
        out["history"] = history
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"[{name}] mean acc {out['mean_acc']:.3f} ± {out['std_acc']:.3f}  -> {path.name}")
    return path
