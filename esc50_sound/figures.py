"""Make the report / demo figures from results/*.json -> figures/*.png.

Usage: uv run python -m esc50_sound.figures
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import ROOT, class_names
from .utils import RESULTS

FIG = ROOT / "figures"

# One colour per model family, used consistently in every figure.
C = {"ast": "#257de0", "cnn": "#f47230", "w2v": "#00b894", "mfcc": "#8a8a8a"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

LABELS = {
    "baseline_mfcc_logreg": ("MFCC + logistic regression", "mfcc"),
    "baseline_mfcc_svm": ("MFCC + SVM", "mfcc"),
    "baseline_mfcc_rf": ("MFCC + random forest", "mfcc"),
    "wav2vec2_linear": ("wav2vec 2.0 frozen + linear", "w2v"),
    "cnn_noaug": ("CNN from scratch", "cnn"),
    "cnn_aug": ("CNN from scratch + augmentation", "cnn"),
    "cnn_aug_e150": ("CNN + augmentation, 150 epochs", "cnn"),
    "ast_linear": ("AST frozen + linear", "ast"),
    "ast_finetune": ("AST fine-tuned", "ast"),
}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "text.color": TEXT,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left", "figure.dpi": 150,
})


def load(name):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def model_comparison():
    rows = [(LABELS[n][0], LABELS[n][1], r["mean_acc"], r["std_acc"])
            for n in LABELS if (r := load(n))]
    rows.sort(key=lambda r: r[2])
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1))
    y = np.arange(len(rows))
    ax.barh(y, [100 * r[2] for r in rows], height=0.6, color=[C[r[1]] for r in rows],
            xerr=[100 * r[3] for r in rows], error_kw={"ecolor": TEXT2, "lw": 1, "capsize": 2})
    for yi, r in zip(y, rows):
        ax.text(100 * (r[2] + r[3]) + 1, yi, f"{100 * r[2]:.1f}%", va="center", color=TEXT, fontsize=9)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 105)
    ax.set_xlabel("accuracy, 5-fold CV (%) - bars show ± 1 std over folds")
    ax.axvline(2, color=TEXT2, lw=0.8, ls=":")
    ax.text(2.8, len(rows) - 0.55, "chance (2%)", color=TEXT2, fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_title("ESC-50: accuracy by model")
    fig.tight_layout()
    fig.savefig(FIG / "model_comparison.png")
    plt.close(fig)


def fewshot():
    lin = json.loads((RESULTS / "fewshot_linear.json").read_text())
    series = [("mfcc_logreg", "MFCC + logistic reg.", "mfcc"),
              ("wav2vec2_linear", "wav2vec 2.0 + linear", "w2v"),
              ("ast_linear", "AST + linear", "ast")]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for key, name, c in series:
        if key not in lin:
            continue
        ks = sorted(map(int, lin[key]))
        m = np.array([lin[key][str(k)]["mean"] for k in ks]) * 100
        s = np.array([lin[key][str(k)]["std"] for k in ks]) * 100
        ax.plot(ks, m, "-o", color=C[c], lw=2, ms=5)
        ax.fill_between(ks, m - s, m + s, color=C[c], alpha=0.12, lw=0)
        ax.text(ks[-1] * 1.12, m[-1], name, color=TEXT, va="center", fontsize=9)
    cnn = [(k, r["mean_acc"] * 100) for k in [4, 8, 16] if (r := load(f"cnn_aug_k{k}"))]
    if cnn and (r := load("cnn_aug")) and "1" in r["fold_acc"]:   # JSON keys are strings
        cnn.append((32, 100 * r["fold_acc"]["1"]))
    if cnn:
        ks, m = zip(*sorted(cnn))
        ax.plot(ks, m, "-s", color=C["cnn"], lw=2, ms=6)
        ax.text(ks[-1] * 1.12, m[-1], "CNN from scratch\n(fold 1 only)", color=TEXT, va="center", fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32\n(all)"])
    ax.set_xlim(0.8, 120)
    ax.set_ylim(0, 100)
    ax.set_xlabel("labelled training clips per class")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Data efficiency: pretraining matters most when labels are scarce")
    fig.tight_layout()
    fig.savefig(FIG / "fewshot.png")
    plt.close(fig)


def learning_curves():
    runs = [(n, LABELS[n][0], ls) for n, ls in [("cnn_noaug", "--"), ("cnn_aug", "-"), ("cnn_aug_e150", ":")]
            if load(n)]
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for n, name, ls in runs:
        h = load(n)["history"]
        ep = np.array(h[next(iter(h))]["epoch"])
        acc = np.mean([h[f]["test_acc"] for f in h], 0) * 100
        loss = np.mean([h[f]["train_loss"] for f in h], 0)
        axes[0].plot(ep, loss, ls, color=C["cnn"], lw=2, label=name)
        axes[1].plot(ep, acc, ls, color=C["cnn"], lw=2, label=name)
    axes[0].set(xlabel="epoch", ylabel="training loss", title="Training loss (mean over folds)")
    axes[1].set(xlabel="epoch", ylabel="test-fold accuracy (%)", title="Test accuracy (mean over folds)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "learning_curves.png")
    plt.close(fig)


def per_class_acc(name):
    r = load(name)
    if not r:
        return None
    correct, total = np.zeros(50), np.zeros(50)
    for t, p in r["preds"].values():
        total[t] += 1
        correct[t] += t == p
    return correct / total * 100


def confusion(name):
    r = load(name)
    cm = np.zeros((50, 50), int)
    for t, p in r["preds"].values():
        cm[t, p] += 1
    return cm


def per_class():
    names = class_names()
    best = "ast_linear"   # complete 5-fold predictions (fine-tune folds 1-2 kept only accuracy)
    cnn = "cnn_aug" if load("cnn_aug") else ("cnn_noaug" if load("cnn_noaug") else None)
    a = per_class_acc(best)
    b = per_class_acc(cnn) if cnn else None
    order = np.argsort(b if b is not None else a)
    fig, ax = plt.subplots(figsize=(7.5, 10))
    y = np.arange(50)
    ax.scatter(a[order], y, color=C["ast"], s=28, zorder=3, label=LABELS[best][0])
    if b is not None:
        ax.scatter(b[order], y, color=C["cnn"], s=28, zorder=3, label=LABELS[cnn][0])
        ax.hlines(y, b[order], a[order], color=GRID, lw=2, zorder=2)
    ax.set_yticks(y, [names[i].replace("_", " ") for i in order], fontsize=8)
    ax.set_xlim(0, 102)
    ax.set_xlabel("per-class accuracy over 5 folds (%)")
    ax.set_title("Per-class accuracy (sorted by the CNN)")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "per_class.png")
    plt.close(fig)


def confusions(top=12):
    names = [n.replace("_", " ") for n in class_names()]
    models = [m for m in ["cnn_aug", "cnn_noaug", "ast_finetune", "ast_linear"] if load(m)]
    models = [m for m in models if m in ("cnn_aug", "ast_linear")]
    fig, axes = plt.subplots(1, len(models), figsize=(5.4 * len(models), 4.4), squeeze=False)
    for ax, m in zip(axes[0], models):
        cm = confusion(m)
        np.fill_diagonal(cm, 0)
        pair = cm + cm.T
        iu = np.triu_indices(50, 1)
        idx = np.argsort(pair[iu])[::-1][:top]
        labels = [f"{names[iu[0][i]]} / {names[iu[1][i]]}" for i in idx][::-1]
        vals = pair[iu][idx][::-1]
        ax.barh(range(len(vals)), vals, color=C[LABELS[m][1]], height=0.6)
        ax.set_yticks(range(len(vals)), labels, fontsize=8)
        ax.set_xlabel("confusions, both directions (of 40 + 40 clips)")
        ax.set_title(LABELS[m][0], fontsize=10)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Most-confused class pairs", x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "confusions.png")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    for f in [model_comparison, fewshot, learning_curves, per_class, confusions]:
        f()
        print("ok", f.__name__)


if __name__ == "__main__":
    main()
