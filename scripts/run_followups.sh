#!/usr/bin/env bash
# Runs after scripts/run_cnn_experiments.sh. One GPU job at a time (17 GB unified memory).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/logs
# 1) CNN few-shot points on fold 1. Same number of gradient steps as the full run
#    (60 epochs x 32 clips/class), so small-k models aren't just under-trained.
for k in 4 8 16; do
  ep=$((60 * 32 / k))
  uv run python -m esc50_sound.train_cnn --name cnn_aug_k$k --k_per_class $k --folds 1 \
    --epochs $ep --eval_every $((ep / 12)) --specaug --mixup 0.4 --roll --gain 2>&1 | tee runs/logs/cnn_aug_k$k.log
done
# 2) Full AST fine-tuning, 5 folds; export the fold-5 model for the demo.
uv run python -m esc50_sound.train_ast finetune --name ast_finetune --export 2>&1 | tee runs/logs/ast_finetune.log
uv run python -m esc50_sound.figures
