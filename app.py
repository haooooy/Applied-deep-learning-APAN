"""Gradio demo: classify environmental sounds with the trained models.

  uv run python app.py            -> http://127.0.0.1:7860

* Upload a file or record from the microphone. Clips longer than 5 s are
  scanned with a sliding 5 s window and shown as a timeline.
* Pick a model: pretrained AST + linear head, fine-tuned AST, or the
  CNN trained from scratch (with a Grad-CAM map of what it listened to).
* The "Results" tab summarises every experiment in results/.
"""

import json
import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from esc50_sound.data import ESC_DIR, N_SAMPLES, SR, fix_length, load_meta, load_wav
from esc50_sound.models import AudioCNN, LogMel

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DEV = torch.device(os.environ.get("DEVICE", "cpu"))
HOP = N_SAMPLES // 2  # 2.5 s hop between windows for long recordings

MODEL_CHOICES = {
    "AST + linear head (pretrained, frozen)": "ast_linear",
    "AST fine-tuned": "ast_finetune",
    "CNN trained from scratch": "cnn",
}


def classes() -> list[str]:
    for f in [MODELS / "ast_linear_head.pt", MODELS / "cnn_aug.pt"]:
        if f.exists():
            return torch.load(f, map_location="cpu")["classes"]
    raise FileNotFoundError("No trained model in models/. See README.")


CLASSES = classes()
PRETTY = [c.replace("_", " ") for c in CLASSES]


# ---------- model loading -------------------------------------------------

@lru_cache
def load_model(kind: str):
    if kind == "cnn":
        ck = torch.load(MODELS / "cnn_aug.pt", map_location="cpu")
        cfg = ck["config"]
        m = AudioCNN(channels=tuple(cfg["channels"]), n_mels=cfg["n_mels"], dropout=cfg["dropout"])
        m.load_state_dict({k: v for k, v in ck["state_dict"].items() if not k.startswith("spec_augment")},
                          strict=False)
        return m.to(DEV).eval()
    from esc50_sound.ast_model import ASTClassifier
    if kind == "ast_linear":
        m = ASTClassifier()
        head = torch.load(MODELS / "ast_linear_head.pt", map_location="cpu")
        lin = torch.nn.Linear(head["weight"].shape[1], head["weight"].shape[0])
        lin.load_state_dict({"weight": head["weight"], "bias": head["bias"]})
        m.head = lin
        return m.to(DEV).eval()
    if kind == "ast_finetune":
        path = next(iter(sorted(MODELS.glob("ast_finetune_fold*.pt"))), None)
        if path is None:
            raise gr.Error("No fine-tuned AST checkpoint in models/. Run train_ast.py finetune --export.")
        from esc50_sound.ast_model import load_backbone
        m = ASTClassifier(backbone=load_backbone())
        m.load_state_dict({k: v.float() for k, v in torch.load(path, map_location="cpu")["state_dict"].items()})
        return m.to(DEV).eval()
    raise ValueError(kind)


def available_models() -> list[str]:
    ok = []
    for label, kind in MODEL_CHOICES.items():
        if kind == "cnn" and (MODELS / "cnn_aug.pt").exists():
            ok.append(label)
        elif kind == "ast_linear" and (MODELS / "ast_linear_head.pt").exists():
            ok.append(label)
        elif kind == "ast_finetune" and list(MODELS.glob("ast_finetune_fold*.pt")):
            ok.append(label)
    return ok


# ---------- inference -----------------------------------------------------

def windows(wave: torch.Tensor) -> tuple[torch.Tensor, np.ndarray]:
    """Split a waveform into 5 s windows (2.5 s hop). Returns (W, N) and start times."""
    if wave.numel() <= N_SAMPLES:
        return fix_length(wave)[None], np.array([0.0])
    starts = list(range(0, wave.numel() - N_SAMPLES + 1, HOP))
    if starts[-1] + N_SAMPLES < wave.numel():
        starts.append(wave.numel() - N_SAMPLES)
    return torch.stack([wave[s:s + N_SAMPLES] for s in starts]), np.array(starts) / SR


@torch.no_grad()
def predict(kind: str, wins: torch.Tensor) -> torch.Tensor:
    model = load_model(kind)
    if kind == "cnn":
        return model(wins.to(DEV)).softmax(-1).cpu()
    from esc50_sound.ast_model import feature_extractor
    x = feature_extractor()([w.numpy() for w in wins], sampling_rate=SR, return_tensors="pt")["input_values"]
    return model(x.to(DEV)).softmax(-1).cpu()


def grad_cam(wave: torch.Tensor, target: int) -> np.ndarray:
    """Grad-CAM on the CNN's last conv block, upsampled to the log-mel grid."""
    model = load_model("cnn")
    x = wave[None].to(DEV)
    with torch.enable_grad():
        fmap = model.features(x)
        fmap.retain_grad()
        model.head(fmap)[0, target].backward()
    w = fmap.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * fmap).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=model.frontend(x).shape[-2:], mode="bilinear")[0, 0]
    cam = cam.detach().cpu().numpy()
    return cam / (cam.max() + 1e-8)


# ---------- plotting ------------------------------------------------------

LOGMEL = LogMel(n_mels=64)


def plot_spectrogram(wave: torch.Tensor, cam: np.ndarray | None, title: str):
    spec = LOGMEL(wave[None])[0, 0].numpy()
    extent = [0, wave.numel() / SR, 0, spec.shape[0]]
    if cam is None:
        fig, ax = plt.subplots(figsize=(9, 3.2))
        ax.imshow(spec, origin="lower", aspect="auto", cmap="magma", extent=extent)
        ax.set(xlabel="time (s)", ylabel="mel band", title=title)
        fig.tight_layout()
        return fig
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
    a1.imshow(spec, origin="lower", aspect="auto", cmap="magma", extent=extent)
    a1.set(ylabel="mel band", title=title.split("  |  ")[0])
    # Grad-CAM: grayscale spectrogram with one orange hue whose opacity = importance
    a2.imshow(spec, origin="lower", aspect="auto", cmap="gray", extent=extent)
    rgba = np.zeros((*cam.shape, 4))
    rgba[..., :3] = matplotlib.colors.to_rgb("#f47230")
    rgba[..., 3] = 0.85 * cam
    a2.imshow(rgba, origin="lower", aspect="auto", extent=extent)
    a2.set(xlabel="time (s)", ylabel="mel band", title=title.split("  |  ")[1] + " (orange = most important)")
    fig.tight_layout()
    return fig


def plot_timeline(probs: torch.Tensor, starts: np.ndarray, top_n: int = 6):
    top = probs.max(0).values.topk(min(top_n, probs.shape[1])).indices
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(top) + 1.2))
    centers = starts + 2.5
    im = ax.imshow(probs[:, top].T.numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=1,
                   extent=[centers[0] - 1.25, centers[-1] + 1.25, len(top) - 0.5, -0.5])
    ax.set_yticks(range(len(top)), [PRETTY[i] for i in top])
    ax.set_xlabel("time (s, window centre)")
    ax.set_title("What the model hears over time (5 s windows, 2.5 s hop)")
    fig.colorbar(im, ax=ax, label="probability", fraction=0.03)
    fig.tight_layout()
    return fig


# ---------- gradio callbacks ---------------------------------------------

def classify(audio_path, model_label):
    if audio_path is None:
        raise gr.Error("Upload or record a sound first.")
    kind = MODEL_CHOICES[model_label]
    raw = load_wav_any_length(audio_path)
    wins, starts = windows(raw)
    probs = predict(kind, wins)
    overall = probs.mean(0)
    label = {PRETTY[i]: float(overall[i]) for i in overall.topk(10).indices}

    best_w = int(probs.max(1).values.argmax())      # most confident window
    target = int(probs[best_w].argmax())
    cam = grad_cam(wins[best_w], target) if kind == "cnn" else None
    t0 = starts[best_w]
    title = f"log-mel spectrogram, {t0:.1f}-{t0 + 5:.1f} s" + (
        f"  |  Grad-CAM for '{PRETTY[target]}'" if cam is not None else "")
    spec_fig = plot_spectrogram(wins[best_w], cam, title)
    timeline = plot_timeline(probs, starts) if len(starts) > 1 else None
    note = (f"{len(starts)} windows analysed." if len(starts) > 1 else "Single 5 s clip.") + (
        "" if kind == "cnn" else "  Grad-CAM is only shown for the CNN.")
    return label, spec_fig, gr.update(value=timeline, visible=timeline is not None), note


def load_wav_any_length(path) -> torch.Tensor:
    import soundfile as sf
    import torchaudio.functional as AF
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = torch.from_numpy(x.mean(1))
    if sr != SR:
        x = AF.resample(x, sr, SR)
    peak = x.abs().max()
    return x / peak * 0.9 if peak > 1.0 else x


def example_clips(n_per_class: int = 1, max_n: int = 16):
    """Held-out fold-5 clips (never seen by the exported models) if ESC-50 is present."""
    if not (ESC_DIR / "meta" / "esc50.csv").exists():
        return []
    m = load_meta()
    m = m[m.fold == 5].groupby("category").head(n_per_class)
    picks = ["dog", "rooster", "rain", "crying_baby", "clock_tick", "church_bells", "chainsaw", "siren",
             "keyboard_typing", "door_wood_knock", "sea_waves", "crackling_fire", "helicopter", "cat",
             "train", "glass_breaking"]
    m = m.set_index("category").loc[[p for p in picks if p in set(m.category)]][:max_n]
    return [[str(ESC_DIR / "audio" / fn)] for fn in m.filename]


# ---------- results tab ---------------------------------------------------

NICE = {
    "baseline_mfcc_logreg": "MFCC + logistic regression",
    "baseline_mfcc_svm": "MFCC + SVM (RBF)",
    "baseline_mfcc_rf": "MFCC + random forest",
    "cnn_noaug": "CNN from scratch, no augmentation",
    "cnn_aug": "CNN from scratch + SpecAugment/mixup/shift",
    "cnn_aug_e150": "CNN from scratch + augmentation, 150 epochs",
    "wav2vec2_linear": "wav2vec 2.0 (speech, self-supervised) frozen + linear",
    "ast_linear": "AST (AudioSet) frozen + linear",
    "ast_finetune": "AST (AudioSet) fine-tuned",
}


def results_table() -> pd.DataFrame:
    rows = []
    for f in sorted(RESULTS.glob("*.json")):
        r = json.loads(f.read_text())
        if "mean_acc" not in r:
            continue
        rows.append({"model": NICE.get(r["name"], r["name"]),
                     "5-fold accuracy": f"{100 * r['mean_acc']:.1f} ± {100 * r['std_acc']:.1f}",
                     "folds": len(r["fold_acc"]), "_acc": r["mean_acc"]})
    if not rows:
        return pd.DataFrame({"model": ["no results yet"]})
    return pd.DataFrame(rows).sort_values("_acc").drop(columns="_acc")


def build_ui():
    models = available_models()
    with gr.Blocks(title="What's that sound? ESC-50 classifier") as demo:
        gr.Markdown("# What's that sound?\nEnvironmental sound classification (50 classes, ESC-50). "
                    "Upload a clip or record one; longer recordings are scanned in 5-second windows.")
        with gr.Tab("Classify"):
            with gr.Row():
                with gr.Column(scale=1):
                    audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Sound")
                    model = gr.Radio(models, value=models[0] if models else None, label="Model")
                    btn = gr.Button("Classify", variant="primary")
                    note = gr.Markdown()
                with gr.Column(scale=2):
                    label = gr.Label(num_top_classes=5, label="Prediction (averaged over windows)")
                    spec = gr.Plot(label="Spectrogram")
                    timeline = gr.Plot(label="Timeline", visible=False)
            ex = example_clips()
            if ex:
                gr.Examples(ex, inputs=[audio], label="Held-out ESC-50 clips (fold 5)")
            btn.click(classify, [audio, model], [label, spec, timeline, note])
        with gr.Tab("Results"):
            gr.Markdown("Accuracy on the official 5-fold cross-validation (mean ± std over folds).")
            gr.Dataframe(results_table(), interactive=False)
            for name, cap in [("model_comparison.png", "All models"),
                              ("fewshot.png", "Accuracy vs. labelled clips per class"),
                              ("learning_curves.png", "CNN learning curves"),
                              ("per_class.png", "Per-class accuracy"),
                              ("confusions.png", "Most-confused class pairs")]:
                if (FIGURES / name).exists():
                    gr.Image(str(FIGURES / name), label=cap, show_label=True)
        gr.Markdown("Data: ESC-50 (Piczak, 2015), CC BY-NC 3.0. Models: AST (Gong et al., 2021), "
                    "wav2vec 2.0 (Baevski et al., 2020), CNN trained here.")
    return demo


if __name__ == "__main__":
    build_ui().launch()
