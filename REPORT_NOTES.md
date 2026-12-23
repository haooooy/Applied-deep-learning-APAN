# Report notes: outline and facts (not the report)

The assignment says the report must not be written entirely by AI. This file is a skeleton
and a factual log to write from. The prose, interpretation and opinions should be yours.

## Suggested structure (~4 pages)

1. **Question and motivation** (½ page)
   - Why environmental sound: hearing aids, smart-home alerts, wildlife monitoring, accessibility.
   - Why it can't be modeled well with classical statistics: 80,000 samples per clip,
     events at arbitrary times, overlapping frequencies. Evidence: MFCC baselines only reach 49-53%.
   - The questions: from scratch vs. pretrained; does the pretraining source matter; how many labels are needed.

2. **Data** (⅓ page)
   - ESC-50: 2,000 clips × 5 s, 50 classes × 40, 5 folds; resampled 44.1 → 16 kHz.
   - Folds keep clips from the same source recording together, so we use them rather than a random split.

3. **Methods** (1 page)
   - Baseline features: 40 MFCC + delta + 5 spectral descriptors, mean/std → 170-d.
   - CNN: log-mel (64 bands, 25 ms / 10 ms) → 4 VGG blocks (32-64-128-256) → freq-mean,
     time max+mean → dropout → linear. 1.19M params. AdamW, OneCycle LR 2e-3, 60 epochs, batch 32.
   - Augmentation: random gain ±6 dB, circular time shift, mixup (Beta 0.4), SpecAugment (2 freq masks ≤24, 2 time masks ≤80).
   - AST: ViT-B (86M) pretrained on ImageNet then AudioSet; positional embeddings center-cropped from
     1024 to 512 frames; pooled [CLS]+[DIST] → head.
     (a) frozen + logistic regression; (b) full fine-tune, lr 2e-5 backbone / 1e-3 head, 6 epochs, SpecAugment.
   - wav2vec 2.0 base: self-supervised on 960 h of LibriSpeech, no labels; mean-pooled hidden states averaged over layers.
   - Protocol: 5-fold CV, final-epoch accuracy, no tuning on the test fold.

4. **Results** (1 page): `figures/model_comparison.png`, `figures/fewshot.png`, `figures/learning_curves.png`,
   `figures/per_class.png`, `figures/confusions.png`. Numbers: see README table / `results/*.json`.
   Points worth discussing (your interpretation):
   - gap between the CNN without and with augmentation (regularization on 1,600 clips)
   - AST linear probe at 1 clip/class (79.7%) vs. CNN trained on all 32
   - wav2vec2 (66%): pretraining helps even from speech, but domain/label match matters far more
   - which classes stay hard and which pairs get confused (look at confusions.png)
   - what fine-tuning adds on top of the frozen probe, at what cost (minutes vs. hours)

5. **Demo** (⅓ page): Gradio app, sliding-window timeline, Grad-CAM. Screenshot it.

6. **Using coding agents** (½ page, required): see the log below; add your own impressions.

7. **Limitations / next steps**: AudioSet label overlap; small dataset (fold variance ±1-4%);
   single seed for the CNN; no real-world noisy test; could try BEATs / CLAP zero-shot, distilling AST into the small CNN.

## Experiment log (facts)

| Date | What | Result |
|---|---|---|
| Dec 14 | MFCC + LR / SVM / RF | 49.1 / 50.5 / 53.2 % |
| Dec 14 | AST frozen + LR | 95.3 ± 1.3 % |
| Dec 14 | Few-shot linear probes (k = 1…32, 5 folds × 3 subsets) | AST 79.7 % at k=1; MFCC 15.3 %; wav2vec2 20.3 % |
| Dec 14 | wav2vec2 frozen + LR | 66.1 ± 2.4 % |
| Dec 15 | CNN no-aug, fold 1 | 84.2 % |
| Dec 15 | CNN no-aug 5-fold (60 ep) | 83.1 ± 1.6 % (84.2 / 81.5 / 83.0 / 85.5 / 81.5) |
| Dec 15 | CNN + aug 5-fold (60 ep) | 83.3 ± 1.3 % (83.2 / 81.7 / 83.2 / 85.8 / 82.5). Still improving at the end: train loss 1.58 vs 0.02 without aug; no-aug test acc plateaued from ep 45 |
| Dec 16-17 | CNN + aug, k = 4 / 8 / 16 per class (fold 1, same #steps) | 61.0 / 72.0 / 80.3 % (vs 83.2 % at k = 32) |
| Dec 16-18 | AST fine-tune folds 1-2 (6 ep) | 95.5 / 98.5 % (linear probe on same folds: 94.3 / 97.3). ~9 min/epoch |
| Dec 18-20 | AST fine-tune stalled in fold 3 | 11 GB swap; epochs took up to 105,747 s. Killed; resumed folds 3-5 with gradient checkpointing + per-fold result files |
| Dec 20 | AST fine-tune folds 3-4 (resumed, ~10 min/epoch) | 95.0 / 97.0 % |
| Dec 20-22 | AST fine-tune fold 5 stalled again | first epoch took 214,246 s (~2.5 days); process stuck in uninterruptible wait with heavy swap. Killed on Dec 22 and fold 5 rerun alone (~12 min/epoch) |
| Dec 22 | AST fine-tune fold 5 | AST_FT_F5 (5-fold mean AST_FT_MEAN) |
| | CNN + aug 150 epochs, 5-fold | dropped: no time left before the deadline after the stalls |

## Coding-agent log (facts to react to)

Tool: Claude Code (Claude Opus 5.5) in the Claude desktop app.

- Planning: the agent proposed three project ideas (LLM-labelled text, audio, images); I picked audio.
- Scaffolding: set up uv, git, and the data download/cache in a few minutes; commits were made per step (see `git log`).
- It chose the experiment design (5-fold CV, no early stopping on test, baselines, wav2vec2 control, few-shot curve).
  The wav2vec2 control and the few-shot curve were added *after* the first AST result (95%) came out too good to be the whole story.
- Bugs and problems hit along the way:
  - **Hidden `.pth` file**: macOS marked the venv's editable-install `.pth` as hidden and Python 3.12 skips hidden
    `.pth` files, so `import esc50_sound` suddenly failed. The agent diagnosed it with `ls -lO` and restructured the
    repo (package at root, `package = false`) so it can't recur on a fresh checkout.
  - **GPU/memory contention**: running AST/wav2vec2 embedding while the CNN trained pushed the Mac (17 GB unified memory)
    into ~7 GB of swap; CNN epochs went from 12 s to 274 s (and 1,075 s). Lesson: one GPU job at a time; queue scripts.
  - **Laptop sleep**: an overnight run stalled for ~18 h because the Mac slept.
  - **AST fine-tune thrashing**: on Dec 18-20 the fine-tune swapped itself to a standstill (process in
    uninterruptible wait, 0.1 % RAM resident, 11 GB swap). The agent noticed only when I asked for a progress
    check. Fix: gradient checkpointing (exact, since AST has no dropout), and saving each fold's result as soon as
    it finishes so a crash doesn't lose earlier folds. Folds 1-2 were recovered from the log (accuracy only).
  - **Wrong model size guess**: the first CNN (4.7M params, 128 mels) took 76 s/epoch; benchmarking first led to a 4× smaller config.
  - Small bugs: a color-key mix-up in the plotting code; JSON turning int fold keys into strings.
- **Second stall (Dec 20-22)**: same symptom in fold 5 even with checkpointing, probably the Mac sleeping or paging
  mid-run. Per-fold saving meant folds 1-4 were safe; only fold 5 was rerun. Not noticed until I asked again.
- **Publishing to GitHub took several rounds**:
  - first repo was private, so the agent couldn't see it (404);
  - no stored git credentials, and the agent won't type passwords or tokens, so I had to push myself;
  - I pasted a token into the chat (a mistake: it had to be revoked), and it failed anyway (403) because the
    fine-grained token had no write access to the repo;
  - the agent then generated an SSH deploy key for this repo only. I first added it to the old repo and
    without "write access", and the agent read GitHub's error messages to tell which;
  - pushed successfully on Dec 22.
- AST adaptation detail the agent handled: cropping AST's positional embeddings from 10.24 s to 5.12 s, then checking the
  cropped model still predicted "Dog/Bark" on a dog clip with the original AudioSet head.
- Things to review yourself (so you understand the code): `train_cnn.py` augment_batch (mixup with soft targets),
  `ast_model.load_backbone` (positional-embedding crop), `app.grad_cam`.
- _Your impressions: what worked, what you had to correct, how much you trusted it, comparison with other models/tools if any._
