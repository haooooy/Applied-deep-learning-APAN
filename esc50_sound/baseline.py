"""Traditional (non-deep) baseline: hand-crafted MFCC summary statistics +
classical classifiers, evaluated with the official 5-fold cross-validation.

This is the "traditional statistical approach" the deep models must beat.
Usage: uv run python -m esc50_sound.baseline
"""

import librosa
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import ROOT, SR, load_dataset
from .utils import save_result

FEAT_CACHE = ROOT / "data" / "mfcc_feats.npy"


def clip_features(wave: np.ndarray) -> np.ndarray:
    """~200-dim summary of one clip: mean/std of MFCCs, their deltas,
    plus a few spectral descriptors (centroid, bandwidth, rolloff, ZCR, RMS)."""
    mfcc = librosa.feature.mfcc(y=wave, sr=SR, n_mfcc=40)
    d1 = librosa.feature.delta(mfcc)
    spec = np.vstack([
        librosa.feature.spectral_centroid(y=wave, sr=SR),
        librosa.feature.spectral_bandwidth(y=wave, sr=SR),
        librosa.feature.spectral_rolloff(y=wave, sr=SR),
        librosa.feature.zero_crossing_rate(wave),
        librosa.feature.rms(y=wave),
    ])
    feats = [mfcc, d1, spec]
    return np.concatenate([np.r_[f.mean(1), f.std(1)] for f in feats])


def mfcc_features(waves: np.ndarray) -> np.ndarray:
    if FEAT_CACHE.exists():
        return np.load(FEAT_CACHE)
    print("Extracting MFCC features...")
    X = np.stack(Parallel(n_jobs=-1)(delayed(clip_features)(w) for w in waves))
    np.save(FEAT_CACHE, X)
    return X


def main() -> None:
    data = load_dataset()
    waves = data["waves"].float().numpy()
    y = data["labels"].numpy()
    folds = data["folds"].numpy()

    X = mfcc_features(waves)
    print("Feature matrix:", X.shape)

    models = {
        "baseline_mfcc_logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
        "baseline_mfcc_svm": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
        "baseline_mfcc_rf": RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=0),
    }
    for name, model in models.items():
        fold_acc, preds = {}, {}
        for f in range(1, 6):
            tr, te = folds != f, folds == f
            model.fit(X[tr], y[tr])
            p = model.predict(X[te])
            fold_acc[f] = float((p == y[te]).mean())
            for i, yt, yp in zip(np.where(te)[0], y[te], p):
                preds[int(i)] = [int(yt), int(yp)]
        save_result(name, {"features": "MFCC40+delta+spectral mean/std", "model": str(model)}, fold_acc, preds)


if __name__ == "__main__":
    main()
