"""Data-efficiency experiment for the cheap models: accuracy vs. number of
labelled training clips per class (k), for

  * MFCC features + logistic regression  (traditional)
  * frozen pretrained embeddings + logistic regression (transfer learning)

5 test folds x 3 random subsets per k. The CNN points come from
train_cnn.py --k_per_class (see scripts/run_fewshot_cnn.sh).

Usage: uv run python -m esc50_sound.fewshot
"""

import json

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .baseline import mfcc_features
from .data import ROOT, load_dataset, split
from .utils import RESULTS

KS = [1, 2, 4, 8, 16, 32]
SEEDS = [0, 1, 2]


def run(X, data, C):
    y = data["labels"].numpy()
    out = {}
    for k in KS:
        accs = []
        for f in range(1, 6):
            tr, te = split(data, f)
            for s in SEEDS:
                rng = np.random.default_rng(1000 * s + f)
                sub = np.concatenate([rng.choice(tr[y[tr] == c], k, replace=False) for c in range(50)])
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
                clf.fit(X[sub], y[sub])
                accs.append(float((clf.predict(X[te]) == y[te]).mean()))
        out[k] = {"mean": float(np.mean(accs)), "std": float(np.std(accs))}
        print(f"  k={k:2d}: {out[k]['mean']:.3f} ± {out[k]['std']:.3f}", flush=True)
    return out


def main():
    data = load_dataset()
    feature_sets = {"mfcc_logreg": (mfcc_features(data["waves"].float().numpy()), 0.1)}
    for name, path in [("ast_linear", "ast_emb.pt"), ("wav2vec2_linear", "wav2vec2_emb.pt")]:
        if (ROOT / "data" / path).exists():
            feature_sets[name] = (torch.load(ROOT / "data" / path).numpy(), 0.5)
    results = {}
    for name, (X, C) in feature_sets.items():
        print(name)
        results[name] = run(X, data, C)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "fewshot_linear.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
