# What's that sound? Environmental sound classification on ESC-50

APAN 5910 Deep Learning, final project (Fall 2026).

**Question.** How far can a model trained *from scratch* on 1,600 labelled clips get at recognising
50 everyday sounds, and how much does *pretraining* help? Does it matter what the pretraining
data was (general audio with overlapping labels vs. unlabelled speech), and how many labels
does each approach need?

**Data.** [ESC-50](https://github.com/karolpiczak/ESC-50) (Piczak, 2015): 2,000 five-second clips,
50 classes (animals, nature, human non-speech, domestic and urban sounds), 40 clips per class,
5 official folds. Every number below uses the official 5-fold cross-validation.

**Models** (all in PyTorch):

| Family | Model | What is trained |
|---|---|---|
| Traditional | MFCC + spectral statistics → logistic regression / SVM / random forest | classifier on 170 hand-made features |
| From scratch | VGG-style CNN on log-mel spectrograms (1.2M params) | everything, ± SpecAugment, mixup, time shift, gain |
| Pretrained (speech, no labels) | wav2vec 2.0 base, frozen | linear head |
| Pretrained (AudioSet, labelled) | Audio Spectrogram Transformer (AST), frozen | linear head |
| Pretrained (AudioSet, labelled) | AST, fine-tuned | whole transformer + head |

## Results

<!-- RESULTS_TABLE -->
| Model | 5-fold accuracy (%) |
|---|---|
| MFCC + logistic regression | 49.1 ± 2.1 |
| MFCC + SVM | 50.5 ± 4.0 |
| MFCC + random forest | 53.2 ± 1.3 |
| wav2vec 2.0 frozen + linear | 66.1 ± 2.4 |
| CNN from scratch, no augmentation (60 epochs) | 83.1 ± 1.6 |
| CNN from scratch + augmentation (60 epochs) | 83.3 ± 1.3 |
| CNN from scratch + augmentation (150 epochs) | _running_ |
| AST frozen + linear | 95.3 ± 1.3 |
| AST fine-tuned | _running_ (folds 1-2: 95.5, 98.5) |

Few-shot (labelled clips per class → accuracy): AST + linear reaches 79.7 % with **one** clip per class;
the CNN from scratch needs 16 clips per class for 80 % (fold 1); MFCC features reach 49 % with all 32.
<!-- /RESULTS_TABLE -->

![model comparison](figures/model_comparison.png)
![few-shot](figures/fewshot.png)

More figures in [`figures/`](figures/); raw per-fold numbers and test predictions in [`results/`](results/).

## Quick start

Requires [uv](https://docs.astral.sh/uv/) (`pip install uv` or `curl -LsSf https://astral.sh/uv/install.sh | sh`).

```bash
git clone https://github.com/haooooy/Final-project-Applied-Deep-Learning.git && cd Final-project-Applied-Deep-Learning
uv sync                       # creates .venv with Python 3.12 + PyTorch etc.
uv run python app.py          # demo at http://127.0.0.1:7860
```

The demo works straight from a checkout: the trained CNN and the AST linear head are in
`models/`, and the AST backbone (~350 MB) is downloaded from Hugging Face on first use.
To get the held-out example clips in the demo, also download the dataset:

```bash
uv run python -m esc50_sound.download     # ~650 MB into data/
```

### Demo features
- upload a file or record with the microphone
- choose the model (CNN from scratch, AST + linear head, fine-tuned AST if trained locally)
- clips longer than 5 s are scanned with a sliding 5 s window → timeline of what is heard when
- Grad-CAM heat-map over the spectrogram shows which time-frequency regions the CNN used
- a *Results* tab with every experiment

## Reproducing the experiments

Everything runs on a laptop; times are for an Apple M4 (MPS backend). Run one GPU job at a time.

```bash
uv run python -m esc50_sound.download          # data
uv run python -m esc50_sound.baseline          # MFCC baselines               (~1 min)
uv run python -m esc50_sound.train_ast linear --export   # AST linear probe  (~6 min)
uv run python -m esc50_sound.probe_wav2vec2    # wav2vec 2.0 linear probe     (~8 min)
uv run python -m esc50_sound.fewshot           # few-shot curves, linear models (~3 min)
./scripts/run_cnn_experiments.sh               # CNN ± augmentation, 5 folds  (~2 h)
./scripts/run_followups.sh                     # CNN few-shot + AST fine-tune (~2-3 h)
uv run python -m esc50_sound.figures           # figures/*.png
```

Evaluation protocol: each fold is the test set once; models are trained on the other four.
There is no early stopping or model selection on the test fold: we report the accuracy at the
final epoch with fixed hyper-parameters.

## Repository layout

```
esc50_sound/
  download.py       fetch ESC-50
  data.py           loading, 16 kHz cache, official folds
  baseline.py       MFCC features + classical classifiers
  models.py         log-mel front end, SpecAugment, CNN
  train_cnn.py      CNN training (augmentation flags, few-shot option)
  ast_model.py      AST backbone with positional embeddings cropped to 5 s
  train_ast.py      AST linear probe and fine-tuning
  probe_wav2vec2.py speech-pretrained control
  fewshot.py        accuracy vs. labelled clips per class
  figures.py        report figures
app.py              Gradio demo
scripts/            experiment queues
results/            per-experiment JSON (per-fold accuracy, test predictions, curves)
figures/            generated plots
models/             small exported weights used by the demo
```

## Data and model citations

- K. J. Piczak. *ESC: Dataset for Environmental Sound Classification.* ACM Multimedia 2015.
  https://github.com/karolpiczak/ESC-50 (CC BY-NC 3.0; clips from freesound.org)
- Y. Gong, Y.-A. Chung, J. Glass. *AST: Audio Spectrogram Transformer.* Interspeech 2021.
  Checkpoint: https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593
- A. Baevski et al. *wav2vec 2.0.* NeurIPS 2020. Checkpoint: https://huggingface.co/facebook/wav2vec2-base
- J. F. Gemmeke et al. *Audio Set.* ICASSP 2017 (AST's pretraining data).
- D. S. Park et al. *SpecAugment.* Interspeech 2019. H. Zhang et al. *mixup.* ICLR 2018.
- Q. Kong et al. *PANNs.* IEEE/ACM TASLP 2020 (CNN design inspiration).
- R. R. Selvaraju et al. *Grad-CAM.* ICCV 2017.

## Note on pretraining overlap
AST was fine-tuned on AudioSet, whose 527 labels include most ESC-50 classes (dog, rain, siren, ...).
ESC-50 clips come from Freesound, not from AudioSet's YouTube videos, so there is no direct test-clip
leakage, but the pretrained model has already learnt these categories. That's why the wav2vec 2.0
(speech-only, self-supervised) control is included.
