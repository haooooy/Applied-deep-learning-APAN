#!/usr/bin/env bash
# Round 2: the 60-epoch augmented CNN was still improving when the LR schedule ended
# (train loss 1.58 vs 0.02 without augmentation), so give it 2.5x more epochs.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/logs
uv run python -m esc50_sound.train_cnn --name cnn_aug_e150 --epochs 150 --eval_every 10 \
  --specaug --mixup 0.4 --roll --gain --export 2>&1 | tee runs/logs/cnn_aug_e150.log
uv run python -m esc50_sound.figures
