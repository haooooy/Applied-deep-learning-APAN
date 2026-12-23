# Report skeleton: write your prose into the ✍️ slots

How to use this file:
- Every number, figure and caption below is checked against `results/*.json`.
- Each ✍️ slot is a question to answer in your own words, with the facts you need underneath. Delete the
  bullets once you've used them. The assignment says the report must not be written entirely by AI, so
  the sentences should be yours.
- Length guide: about 1,600–1,900 words of prose plus 3–4 figures and one table comes to roughly 4 pages.
- To get a PDF, paste the result into Google Docs or Word, or open this file in VS Code and use
  "Markdown: Print/Export".

---

# How much does pretraining buy you? Environmental sound classification on ESC-50

**[Your name]** · APAN 5910 Applied Deep Learning · Fall 2026
Code: https://github.com/haooooy/Applied-deep-learning-APAN

## 1. Question and motivation  (~250 words)

✍️ *What problem are you solving, and why should anyone care? Why is it a deep-learning problem rather than a
classical-statistics one? State your questions.*

- Use cases: hearing aids / accessibility alerts, smart-home monitoring, wildlife and urban noise monitoring.
- Why classical methods struggle:
  - a 5 s clip at 16 kHz is 80,000 samples;
  - events happen at arbitrary times and overlap in frequency;
  - hand-made summary features (MFCC mean/std) throw away the time structure.
- Evidence from this project: MFCC + LR / SVM / RF only reach 49–53 %.
- The three questions:
  1. Can a small CNN trained from scratch compete with a large pretrained model?
  2. Does *what* the model was pretrained on matter? Compare general audio (AST) with speech only (wav2vec 2.0).
  3. How many labelled clips per class do you actually need?

## 2. Data  (~150 words)

✍️ *Describe the dataset and how you evaluated.*

- **ESC-50** (Piczak, 2015):
  - 2,000 clips × 5 s, 50 classes × 40 clips each;
  - 5 broad groups: animals, natural soundscapes, human non-speech, domestic, urban;
  - license CC BY-NC 3.0.
- Resampled from 44.1 kHz to 16 kHz (the rate both pretrained models expect) and cached as one tensor.
- Evaluation: the dataset's **5 official folds**, which keep clips cut from the same original recording in the
  same fold, so a random split would leak. Every number is 5-fold cross-validation, mean ± std of the
  **final-epoch** test accuracy, with no early stopping or tuning on the test fold.
- Caveat for the limitations section: AudioSet (AST's pretraining data) partly overlaps ESC-50's source (Freesound).

## 3. Methods  (~400 words)

✍️ *Describe each model family in a few sentences: what it is and why you included it.*

| Family | Input | Model | Trainable params | Training |
|---|---|---|---|---|
| Classical baseline | 170-d MFCC summary (40 MFCC + Δ + 5 spectral, mean & std) | LR / SVM / RF | — | sklearn |
| CNN from scratch | log-mel, 64 bands, 25 ms window / 10 ms hop | 4 VGG blocks (32-64-128-256) → freq-mean → time max+mean → linear | 1.19 M | AdamW, OneCycle 2e-3, 60 epochs, batch 32 |
| AST frozen | 128-band fbank, 512 frames | ViT-B pretrained ImageNet → AudioSet; embedding → logistic regression | 38 K (head only) | seconds |
| AST fine-tuned | same | whole network + new head | 86 M | lr 2e-5 backbone / 1e-3 head, 6 epochs, batch 16, SpecAugment |
| wav2vec 2.0 frozen | raw waveform | self-supervised on 960 h LibriSpeech speech; mean-pooled hidden states averaged over layers → LR | head only | seconds |

- CNN augmentation:
  - random gain ±6 dB;
  - circular time shift;
  - mixup (Beta 0.4, soft labels);
  - SpecAugment (2 frequency masks ≤ 24 bins, 2 time masks ≤ 80 frames).
- AST adaptation: AST was pretrained on 10.24 s inputs and ESC-50 clips are 5 s. The positional embeddings were
  centre-cropped from 1024 to 512 frames. Sanity check: the cropped model with its original AudioSet head still
  labels a dog clip "Animal / Dog / Bark".
- Fine-tuning on a 17 GB laptop needed gradient checkpointing. It gives identical results here because AST has no dropout.
- Few-shot experiment:
  - for k ∈ {1, 2, 4, 8, 16, 32} labelled clips per class, train only on that subset and test on the full held-out fold;
  - linear probes: 5 folds × 3 random subsets each;
  - CNN: fold 1 only, with the same number of optimiser steps as the full run.

## 4. Results  (~550 words + figures)

**Table 1. 5-fold cross-validation accuracy (%)**

| Model | Mean ± std | Folds 1–5 |
|---|---|---|
| MFCC + logistic regression | 49.1 ± 2.1 | |
| MFCC + SVM | 50.5 ± 4.0 | |
| MFCC + random forest | 53.2 ± 1.3 | |
| wav2vec 2.0 frozen + linear | 66.1 ± 2.4 | |
| CNN from scratch, no augmentation | 83.1 ± 1.6 | 84.2 / 81.5 / 83.0 / 85.5 / 81.5 |
| CNN from scratch + augmentation | 83.3 ± 1.3 | 83.2 / 81.7 / 83.2 / 85.8 / 82.5 |
| AST frozen + linear | 95.3 ± 1.3 | 94.3 / 97.3 / 94.5 / 96.5 / 94.0 |
| AST fine-tuned (6 epochs) | **95.9 ± 1.6** | 95.5 / 98.5 / 95.0 / 97.0 / 93.8 |

![Model comparison](figures/model_comparison.png)
*Figure 1. 5-fold accuracy per model; error bars are ± 1 std across folds. Chance is 2 %.*

✍️ *What's the headline? Which gaps surprised you?*
- Pretraining gap: AST frozen (95.3) vs the best from-scratch CNN (83.3) is 12 points. The probe trains in
  seconds; the CNN takes ~12 min per fold.
- Fine-tuning AST adds only +0.6 points on average over the frozen probe. Per fold: +1.2, +1.2, +0.5, +0.5
  and −0.3, so on fold 5 it was slightly *worse*. That's within the fold-to-fold noise, at ~1 h of training per
  fold (on a laptop that kept stalling) versus seconds for the probe. Was it worth it?
- wav2vec 2.0 at 66 % beats MFCC (≈ 50 %) but is far below AST. Pretraining on speech helps a little; matching
  the domain (general audio) helps far more.

![Few-shot](figures/fewshot.png)
*Figure 2. Accuracy versus labelled clips per class (log scale). Lines: frozen-feature linear probes
(5 folds × 3 subsets). Orange points: CNN from scratch (fold 1).*

✍️ *The data-efficiency story.*
- AST with **1** clip per class reaches 79.7 %, close to the CNN trained on all 32 (83 %).
- At k = 1 / 4 / 16:
  - AST: 79.7 / 91.1 / 94.4
  - wav2vec2: 20.3 / 37.9 / 57.8
  - MFCC: 15.3 / 27.8 / 42.1
  - CNN: — / 61.0 / 80.3
- What does this mean for someone with a new sound category and only a handful of recordings?

![Learning curves](figures/learning_curves.png)
*Figure 3. CNN training loss and test accuracy per epoch, with and without augmentation (5-fold mean).*

✍️ *Augmentation: why did it barely change the final number?*
- Without augmentation: train loss falls to 0.02 and test accuracy plateaus from about epoch 45.
- With augmentation: train loss is still 1.58 at epoch 60. Test accuracy climbs more slowly and only catches up
  at the very end, when the OneCycle learning rate has annealed to near zero. The model was regularised but
  probably under-trained.
- A 150-epoch run was planned but not finished (Section 7). Say whether you'd expect it to help, and why.

![Confusions](figures/confusions.png)
*Figure 4. Most-confused class pairs, counted in both directions over all 5 test folds (each class has 40 clips):
CNN from scratch + augmentation (left) vs AST frozen + linear (right).*
(`figures/per_class.png` is an alternative if you'd rather show per-class accuracy.)

✍️ *Error analysis: what kinds of mistakes does each model make?*
- CNN's top confusions: footsteps/fireworks (16), hen/laughing (13), helicopter/airplane (8), coughing/laughing (7).
  Several are short impulsive or voiced sounds that look alike in a spectrogram.
- AST's top confusions: washing machine/helicopter and helicopter/airplane (8 each), washing machine/engine,
  sea waves/wind (5). These are almost all steady broadband "drone" or noise textures, which even people
  find hard on 5 s clips.
- What does it suggest that AST's remaining errors are mostly between sounds that genuinely resemble each other?

## 5. Demo  (~120 words + screenshot)

✍️ *What the app does and what you'd show someone.*
- Run with `uv run python app.py`; Gradio opens at http://127.0.0.1:7860.
- Upload or record any length of audio and choose a model: AST + linear head, AST fine-tuned, or the CNN.
- Long recordings are split into 5 s windows with a 2.5 s hop. The output is a timeline of the top class over
  time plus the averaged top-5.
- Test that worked: a 15 s mix of dog → rain → siren gave the right timeline.
- Grad-CAM for the CNN highlights which time–frequency regions drove the prediction (e.g. bell strikes for
  "church bells").
- A Results tab shows the table and figures.
- 📸 Take a screenshot of the timeline or Grad-CAM view for the report.

## 6. Working with a coding agent  (~400 words, required)

✍️ *This section has to be in your own voice. What did you hand over, what did you check, and where did it help
or hurt? Use the log below for concrete examples. Two or three specific stories beat a general summary.*

Facts you can draw on (more detail in `REPORT_NOTES.md`):
- Tool: Claude Code (Claude Opus 5.5) in the Claude desktop app, working in the repo and terminal directly.
- **Worked well:**
  - scaffolding (uv, git, data cache) in minutes;
  - proposing a stronger experiment design than first planned: the wav2vec2 control and the few-shot curve
    were added after the first AST result (95 %) looked too good to be the whole story;
  - diagnosing obscure environment bugs. Example: macOS marked the venv's `.pth` file hidden, and Python 3.12
    skips hidden `.pth` files.
- **Didn't work well:**
  - Resource awareness on a laptop:
    - running two GPU jobs at once pushed the Mac into ~7 GB of swap, and CNN epochs went from 12 s to 274–1,075 s;
    - the AST fine-tune swapped itself to a standstill twice. The fold 3 epoch took 105,747 s (Dec 18–20); the
      fold 5 epoch took 214,246 s (Dec 20–22);
    - the agent only noticed when asked for a progress check. Fixes: gradient checkpointing and per-fold saving.
  - The first CNN design was too big (76 s/epoch). Benchmarking first led to a 4× smaller model.
  - Time: these stalls cost about 4 days and forced dropping the planned 150-epoch CNN run.
  - Publishing to GitHub took several rounds:
    - private-repo 404;
    - a fine-grained token without write scope (403);
    - a deploy key first added to the wrong repo, then without write access;
    - the agent can't (and shouldn't) type credentials, so each step needed me.
- **What I verified myself:** ✍️ e.g. read `train_cnn.py` (mixup with soft targets), `ast_model.load_backbone`
  (positional-embedding crop), `app.grad_cam`; checked that the protocol has no test-fold tuning.
- ✍️ Your impressions: how much did you trust it? What would you do differently? Did you compare with other
  models or tools?

## 7. Limitations and next steps  (~150 words)

✍️ *Be honest about what the numbers can and can't support.*
- AudioSet ↔ ESC-50 source overlap (Freesound) may flatter AST.
- Small test folds (400 clips): fold-to-fold spread is ±1–4 points, so differences under ~2 points aren't meaningful.
- The CNN used a single seed; its few-shot points come from fold 1 only.
- The augmented CNN was under-trained at 60 epochs. The 150-epoch run was dropped for time.
- No test on real-world noisy recordings.
- Next: BEATs or CLAP (zero-shot from text labels); distilling AST into the small CNN for on-device use.

## References

- K. J. Piczak. *ESC: Dataset for Environmental Sound Classification.* Proc. ACM Multimedia, 2015.
  https://github.com/karolpiczak/ESC-50 (CC BY-NC 3.0)
- Y. Gong, Y.-A. Chung, J. Glass. *AST: Audio Spectrogram Transformer.* Interspeech 2021. Checkpoint
  `MIT/ast-finetuned-audioset-10-10-0.4593` (Hugging Face).
- A. Baevski, H. Zhou, A. Mohamed, M. Auli. *wav2vec 2.0.* NeurIPS 2020. Checkpoint `facebook/wav2vec2-base`.
- J. F. Gemmeke et al. *Audio Set.* ICASSP 2017.
- D. S. Park et al. *SpecAugment.* Interspeech 2019. · H. Zhang et al. *mixup.* ICLR 2018.
- R. R. Selvaraju et al. *Grad-CAM.* ICCV 2017.
