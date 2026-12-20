"""Transfer learning with the AudioSet-pretrained AST, 5-fold CV.

Two settings:
  linear    frozen AST encoder -> logistic regression on pooled embeddings
  finetune  update the whole transformer + new head (SpecAugment + mixup)

Examples:
  uv run python -m esc50_sound.train_ast linear
  uv run python -m esc50_sound.train_ast finetune --epochs 6
  uv run python -m esc50_sound.train_ast finetune --epochs 6 --folds 5 --export
"""

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.transforms as T
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .ast_model import ASTClassifier, compute_features
from .data import ROOT, load_dataset, split
from .utils import MODELS, RESULTS, device, save_result, seed_everything

FEAT_CACHE = ROOT / "data" / "ast_feats.pt"
EMB_CACHE = ROOT / "data" / "ast_emb.pt"


def load_features(data) -> torch.Tensor:
    if FEAT_CACHE.exists():
        return torch.load(FEAT_CACHE)
    print("Computing AST fbank features for 2000 clips...")
    feats = compute_features(data["waves"]).half()
    torch.save(feats, FEAT_CACHE)
    return feats


@torch.no_grad()
def embed_all(model, feats, dev, bs=32) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(feats), bs):
        out.append(model.embed(feats[i:i + bs].to(dev).float()).cpu())
    return torch.cat(out)


def run_linear(data, feats, dev, args):
    if EMB_CACHE.exists():
        emb = torch.load(EMB_CACHE)
    else:
        print("Embedding all clips with frozen AST...")
        emb = embed_all(ASTClassifier().to(dev), feats, dev)
        torch.save(emb, EMB_CACHE)
    X, y = emb.numpy(), data["labels"].numpy()
    fold_acc, preds = {}, {}
    for f in args.folds:
        tr, te = split(data, f)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=5000))
        clf.fit(X[tr], y[tr])
        p = clf.predict(X[te])
        fold_acc[f] = float((p == y[te]).mean())
        preds.update({int(i): [int(y[i]), int(pi)] for i, pi in zip(te, p)})
        print(f"fold {f}: {fold_acc[f]:.3f}")
        if args.export and f == args.folds[-1]:
            # Fold the scaler into one torch Linear layer (768 -> 50) for the demo:
            # W((x - mu) / s) + b  ==  (W / s) x + (b - W mu / s)
            sc, lr = clf[0], clf[1]
            W = lr.coef_ / sc.scale_
            b = lr.intercept_ - W @ sc.mean_
            MODELS.mkdir(exist_ok=True)
            torch.save({"weight": torch.tensor(W, dtype=torch.float32), "bias": torch.tensor(b, dtype=torch.float32),
                        "fold": f, "test_acc": fold_acc[f], "classes": data["classes"]},
                       MODELS / "ast_linear_head.pt")
            print("exported", MODELS / "ast_linear_head.pt")
    save_result("ast_linear", {"mode": "frozen AST + logistic regression", "C": args.C}, fold_acc, preds)


def finetune_fold(data, feats, labels, fold, args, dev):
    seed_everything(args.seed + fold)
    tr, te = split(data, fold)
    model = ASTClassifier()
    if args.grad_ckpt:  # recompute activations in backward: same maths (dropout is 0), far less memory
        model.backbone.gradient_checkpointing_enable()
    model = model.to(dev)
    head_params = list(model.head.parameters())
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr},
        {"params": head_params, "lr": args.head_lr},
    ], weight_decay=args.wd)
    steps = math.ceil(len(tr) / args.bs) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.head_lr], total_steps=steps,
                                                pct_start=0.1)
    fmask = T.FrequencyMasking(args.freqm, iid_masks=True)
    tmask = T.TimeMasking(args.timem, iid_masks=True)
    hist = {"epoch": [], "train_loss": [], "test_acc": []}

    def evaluate():
        model.eval()
        ps = []
        with torch.no_grad():
            for i in range(0, len(te), 32):
                ps.append(model(feats[te[i:i + 32]].to(dev).float()).argmax(1).cpu())
        ps = torch.cat(ps).numpy()
        return float((ps == labels[te]).mean()), ps

    for ep in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), args.bs):
            b = perm[i:i + args.bs]
            x = feats[b].to(dev).float()                       # (B, frames, mels)
            x = tmask(fmask(x.transpose(1, 2).unsqueeze(1))).squeeze(1).transpose(1, 2)
            t = F.one_hot(torch.as_tensor(labels[b], device=dev), 50).float()
            if args.mixup > 0:
                lam = float(np.random.beta(args.mixup, args.mixup))
                j = torch.randperm(len(b), device=dev)
                x, t = lam * x + (1 - lam) * x[j], lam * t + (1 - lam) * t[j]
            loss = torch.sum(-t * F.log_softmax(model(x), 1), 1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        acc, _ = evaluate()
        hist["epoch"].append(ep)
        hist["train_loss"].append(float(np.mean(losses)))
        hist["test_acc"].append(acc)
        print(f"  fold {fold} ep {ep} loss {np.mean(losses):.3f} test acc {acc:.3f} ({time.time() - t0:.0f}s)",
              flush=True)
    acc, ps = evaluate()
    return model, acc, {int(i): [int(labels[i]), int(p)] for i, p in zip(te, ps)}, hist


def run_finetune(data, feats, dev, args):
    """Each finished fold is written to results/<name>_folds/fold<k>.json straight away,
    so an interrupted run resumes at the next fold instead of starting over."""
    labels = data["labels"].numpy()
    fold_dir = RESULTS / f"{args.name}_folds"
    fold_dir.mkdir(parents=True, exist_ok=True)
    for f in args.folds:
        if (fold_dir / f"fold{f}.json").exists():
            print(f"fold {f}: already done, skipping")
            continue
        model, acc, pr, h = finetune_fold(data, feats, labels, f, args, dev)
        print(f"fold {f}: test acc {acc:.3f}", flush=True)
        (fold_dir / f"fold{f}.json").write_text(json.dumps({"acc": acc, "preds": pr, "history": h}))
        if args.export and f == args.folds[-1]:
            MODELS.mkdir(exist_ok=True)
            sd = {k: v.half() for k, v in model.state_dict().items()}
            path = MODELS / f"{args.name}_fold{f}.pt"
            torch.save({"state_dict": sd, "config": vars(args), "fold": f, "test_acc": acc,
                        "classes": data["classes"]}, path)
            print("exported", path)
        del model
        torch.mps.empty_cache() if dev.type == "mps" else None
    fold_acc, preds, hists, notes = {}, {}, {}, []
    for f in range(1, 6):
        path = fold_dir / f"fold{f}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        fold_acc[f], hists[f] = r["acc"], r["history"]
        preds.update(r.get("preds") or {})
        if r.get("note"):
            notes.append(f"fold {f}: {r['note']}")
    save_result(args.name, {**vars(args), "notes": notes}, fold_acc, preds, hists)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["linear", "finetune"])
    p.add_argument("--name", default="ast_finetune")
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--C", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--freqm", type=int, default=24)
    p.add_argument("--timem", type=int, default=96)
    p.add_argument("--mixup", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--export", action="store_true")
    p.add_argument("--no_grad_ckpt", dest="grad_ckpt", action="store_false")
    args = p.parse_args()

    dev = device()
    data = load_dataset()
    feats = load_features(data)
    (run_linear if args.mode == "linear" else run_finetune)(data, feats, dev, args)


if __name__ == "__main__":
    main()
