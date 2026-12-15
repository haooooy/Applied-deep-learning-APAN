"""Train the from-scratch CNN with official 5-fold cross-validation.

We report the test-fold accuracy at the *final* epoch (no early stopping on
the test fold, so there is no peeking). Test accuracy is also logged every
few epochs purely to draw learning curves.

Examples:
  uv run python -m esc50_sound.train_cnn --name cnn_noaug
  uv run python -m esc50_sound.train_cnn --name cnn_aug --specaug --mixup 0.4 --roll --gain
  uv run python -m esc50_sound.train_cnn --name cnn_aug --specaug --mixup 0.4 --roll --gain --folds 5 --export
"""

import argparse
import math
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import N_SAMPLES, load_dataset, split
from .models import AudioCNN, count_params
from .utils import MODELS, ROOT, device, save_result, seed_everything


def augment_batch(x, y, args, n_classes):
    """Waveform-level augmentation on the GPU. Returns waves and soft targets."""
    b = x.shape[0]
    if args.gain:   # random gain in [-6, +6] dB
        x = x * (10 ** (torch.empty(b, 1, device=x.device).uniform_(-6, 6) / 20))
    if args.roll:   # random circular time shift (sounds can occur anywhere in the clip)
        shifts = torch.randint(0, N_SAMPLES, (b,), device=x.device)
        idx = (torch.arange(N_SAMPLES, device=x.device)[None, :] - shifts[:, None]) % N_SAMPLES
        x = torch.gather(x, 1, idx)
    t = F.one_hot(y, n_classes).float()
    if args.mixup > 0:  # mix pairs of clips and their labels
        lam = torch.distributions.Beta(args.mixup, args.mixup).sample((b,)).to(x.device)
        lam = torch.maximum(lam, 1 - lam)
        perm = torch.randperm(b, device=x.device)
        x = lam[:, None] * x + (1 - lam[:, None]) * x[perm]
        t = lam[:, None] * t + (1 - lam[:, None]) * t[perm]
    if args.label_smoothing > 0:
        t = t * (1 - args.label_smoothing) + args.label_smoothing / n_classes
    return x, t


@torch.no_grad()
def evaluate(model, waves, labels, idx, bs=64):
    model.eval()
    preds = []
    for i in range(0, len(idx), bs):
        preds.append(model(waves[idx[i:i + bs]].float()).argmax(1))
    preds = torch.cat(preds)
    return (preds == labels[idx]).float().mean().item(), preds.cpu().numpy()


def train_fold(data, waves, labels, fold, args, dev):
    seed_everything(args.seed + fold)
    tr, te = split(data, test_fold=fold)
    if args.k_per_class:  # few-shot: keep k random training clips per class
        rng = np.random.default_rng(args.seed + fold)
        y = data["labels"].numpy()[tr]
        tr = np.concatenate([rng.choice(tr[y == c], args.k_per_class, replace=False) for c in range(50)])
    tr_t, te_t = torch.as_tensor(tr, device=dev), torch.as_tensor(te, device=dev)
    model = AudioCNN(channels=tuple(args.channels), n_mels=args.n_mels,
                     spec_augment=args.specaug, dropout=args.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = math.ceil(len(tr) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=steps_per_epoch, pct_start=0.1)
    hist = {"epoch": [], "train_loss": [], "test_acc": []}
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        perm = tr_t[torch.randperm(len(tr_t), device=dev)]
        for i in range(0, len(perm), args.bs):
            b = perm[i:i + args.bs]
            x, t = augment_batch(waves[b].float(), labels[b], args, 50)
            loss = torch.sum(-t * F.log_softmax(model(x), 1), 1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        if ep % args.eval_every == 0 or ep == args.epochs:
            acc, _ = evaluate(model, waves, labels, te_t)
            hist["epoch"].append(ep)
            hist["train_loss"].append(float(np.mean(losses)))
            hist["test_acc"].append(acc)
            print(f"  fold {fold} ep {ep:3d} loss {np.mean(losses):.3f} test acc {acc:.3f} ({time.time() - t0:.0f}s/ep)",
                  flush=True)
    acc, preds = evaluate(model, waves, labels, te_t)
    ckpt_dir = ROOT / "runs" / args.name / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = {"state_dict": model.state_dict(), "config": vars(args), "fold": fold, "test_acc": acc,
            "classes": data["classes"]}
    torch.save(ckpt, ckpt_dir / f"fold{fold}.pt")
    return acc, dict(zip(map(int, te), map(int, preds))), hist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--channels", type=int, nargs="+", default=[32, 64, 128, 256])
    p.add_argument("--n_mels", type=int, default=64)
    p.add_argument("--specaug", action="store_true")
    p.add_argument("--mixup", type=float, default=0.0, help="Beta(a,a) mixup; 0 disables")
    p.add_argument("--roll", action="store_true")
    p.add_argument("--gain", action="store_true")
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k_per_class", type=int, default=0, help="few-shot: train on k clips per class")
    p.add_argument("--export", action="store_true", help="copy the last fold's model to models/")
    args = p.parse_args()

    dev = device()
    data = load_dataset()
    waves = data["waves"].to(dev)          # whole dataset fits on the GPU (320 MB fp16)
    labels = data["labels"].to(dev)
    n = count_params(AudioCNN(channels=tuple(args.channels), n_mels=args.n_mels))
    print(f"{args.name}: {n / 1e6:.2f}M params on {dev}; {vars(args)}")

    fold_acc, preds, hists = {}, {}, {}
    for fold in args.folds:
        acc, pr, h = train_fold(data, waves, labels, fold, args, dev)
        fold_acc[fold], hists[fold] = acc, h
        preds.update(pr)
        print(f"fold {fold}: test acc {acc:.3f}", flush=True)
    labels_np = data["labels"].numpy()
    preds = {i: [int(labels_np[i]), p] for i, p in preds.items()}
    save_result(args.name, {**vars(args), "params": n}, fold_acc, preds, hists)
    if args.export:
        MODELS.mkdir(exist_ok=True)
        src = ROOT / "runs" / args.name / "checkpoints" / f"fold{args.folds[-1]}.pt"
        shutil.copy(src, MODELS / f"{args.name}.pt")
        print("exported", MODELS / f"{args.name}.pt")


if __name__ == "__main__":
    main()
