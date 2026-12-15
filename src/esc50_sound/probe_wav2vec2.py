"""Control for the AST result: a frozen encoder pretrained *without labels and
on speech only* (wav2vec 2.0 base, self-supervised on LibriSpeech).

AST was supervised on AudioSet, whose label set overlaps ESC-50 (dog, rain,
siren, ...). If wav2vec2 embeddings do much worse, the gain comes largely
from domain- and label-matched pretraining, not from "any big transformer".

Embedding = mean over time of every hidden layer, averaged across layers.
Usage: uv run python -m esc50_sound.probe_wav2vec2
"""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoFeatureExtractor, Wav2Vec2Model

from .data import ROOT, SR, load_dataset, split
from .utils import device, save_result

CHECKPOINT = "facebook/wav2vec2-base"
EMB_CACHE = ROOT / "data" / "wav2vec2_emb.pt"


@torch.no_grad()
def embed(data, dev, bs=16):
    fe = AutoFeatureExtractor.from_pretrained(CHECKPOINT)
    model = Wav2Vec2Model.from_pretrained(CHECKPOINT).to(dev).eval()
    out = []
    waves = data["waves"]
    for i in range(0, len(waves), bs):
        x = fe([w.float().numpy() for w in waves[i:i + bs]], sampling_rate=SR, return_tensors="pt")
        hs = model(x["input_values"].to(dev), output_hidden_states=True).hidden_states
        out.append(torch.stack([h.mean(1) for h in hs]).mean(0).cpu())
    return torch.cat(out)


def main():
    data = load_dataset()
    if EMB_CACHE.exists():
        emb = torch.load(EMB_CACHE)
    else:
        emb = embed(data, device())
        torch.save(emb, EMB_CACHE)
    X, y = emb.numpy(), data["labels"].numpy()
    fold_acc, preds = {}, {}
    for f in range(1, 6):
        tr, te = split(data, f)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000)).fit(X[tr], y[tr])
        p = clf.predict(X[te])
        fold_acc[f] = float((p == y[te]).mean())
        preds.update({int(i): [int(y[i]), int(pi)] for i, pi in zip(te, p)})
    save_result("wav2vec2_linear", {"mode": "frozen wav2vec2-base (speech SSL) + logistic regression"},
                fold_acc, preds)


if __name__ == "__main__":
    main()
