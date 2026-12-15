#!/usr/bin/env bash
# CNN-from-scratch experiments, 5-fold CV each (~1 h per run on an Apple M4).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/logs
uv run python -m esc50_sound.train_cnn --name cnn_noaug 2>&1 | tee runs/logs/cnn_noaug.log
uv run python -m esc50_sound.train_cnn --name cnn_aug --specaug --mixup 0.4 --roll --gain --export 2>&1 | tee runs/logs/cnn_aug.log
