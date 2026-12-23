# How much does pretraining buy you? Environmental sound classification on ESC-50

**Haoyuan Chi** · APAN 5910 Applied Deep Learning · Fall 2026  
Code: https://github.com/haooooy/Applied-deep-learning-APAN

## 1. Question and motivation

My background in physics and computer science has made me interested in how raw signals can be transformed into meaningful information. Environmental sound classification is a particularly interesting application because people naturally use sound to understand their surroundings, often without consciously thinking about it. A dog barking, a smoke alarm or a vehicle approaching can communicate important information without any visual input. An automated system that recognises these sounds could support people with hearing impairments, provide alerts in smart homes, and help researchers monitor wildlife or urban noise.

However, recognising environmental sounds is not a straightforward statistical classification problem. After resampling to 16 kHz, a five-second recording contains 80,000 samples. The relevant sound may occur anywhere within the recording, and different classes may share similar frequencies or energy levels. Traditional summary statistics can describe the overall characteristics of a recording but may discard important temporal and spectral patterns. This limitation is reflected in my experiments, where classical models using summarised MFCC features achieve only 49–53% accuracy.

What interests me most is not simply achieving the highest possible accuracy, but understanding how much of a deep learning model's performance comes from prior knowledge. In practical applications, collecting and labelling audio is expensive, and training a large model from scratch may be computationally impractical. If pretrained representations can transfer effectively to a new task, they could significantly reduce both requirements. Therefore, this project investigates three questions:

1. Can a small CNN trained from scratch compete with a large pretrained model?
2. Does the pretraining domain matter (general audio vs speech)?
3. How many labelled clips per class are actually needed?

## 2. Data

I used ESC-50 (Piczak, 2015), a public benchmark of 2,000 five-second clips drawn from Freesound and labelled
into 50 classes, 40 clips each. The classes span five groups: animals, natural soundscapes, human non-speech
sounds, domestic sounds, and urban noises. The dataset comes with five predefined folds that keep clips cut from
the same original recording together. A random split would let near-duplicate clips leak between training and
test, so I used these folds throughout.

All clips were resampled from 44.1 kHz to 16 kHz, the rate both pretrained models expect, and cached as a single
tensor. Every result below is 5-fold cross-validation: train on four folds, test on the fifth, and report the
mean and standard deviation across the five test folds. I report the accuracy at the final epoch, with no early
stopping and no hyperparameter choices made on a test fold.

## 3. Methods

I compared four families of models, ordered from least to most prior knowledge.

**Classical baseline.** For each clip I computed 40 MFCCs, their deltas and five spectral descriptors
(spectral centroid, bandwidth and roll-off, zero-crossing rate and RMS energy). Taking the mean and standard deviation of each
over time gives a 170-dimensional vector, which I classified with logistic regression, an RBF-kernel SVM and a random
forest.

**CNN from scratch.**
- Input: a log-mel spectrogram (64 bands, 25 ms window, 10 ms hop).
- Body: four VGG-style blocks (two 3×3 convolutions with batch norm and ReLU, with 2×2 average pooling between blocks) with 32, 64, 128 and
  256 channels.
- Pooling: the feature map is averaged over frequency, then max- and mean-pooled over time, so the network can
  respond to a short event anywhere in the clip.
- Size: 1.19 M parameters, trained with AdamW, a one-cycle learning rate (peak 2e-3), batch size 32, for 60 epochs.
- I trained it twice: once without augmentation, and once with random gain (±6 dB), circular time shifts, mixup
  (Beta(0.4), soft labels) and SpecAugment (two frequency masks ≤ 24 bins, two time masks ≤ 80 frames).

An earlier, larger version (4.7 M parameters, 128 mel bands) took 76 s per epoch on my laptop. After
benchmarking, I settled on this smaller model at about 12 s per epoch.

**Audio Spectrogram Transformer (AST).** AST (Gong et al., 2021) is a ViT-Base transformer, initialised from
ImageNet and then trained on AudioSet, two million YouTube clips labelled with 527 sound classes. It was trained
on 10.24 s inputs, so I centre-cropped its positional embeddings to 512 frames (5.12 s). As a check, the cropped
model with its original AudioSet head still labelled a dog clip "Animal / Dog / Bark". I used AST in two ways:
1. **Frozen:** extract one embedding per clip (the average of its two summary tokens) and fit a logistic
   regression. Only the 38 K-parameter head is trained.
2. **Fine-tuned:** train all 86 M parameters plus a new head for 6 epochs. Learning rates were 2e-5 for the
   backbone and 1e-3 for the head, with SpecAugment. To fit in 17 GB of shared memory I used gradient
   checkpointing, which does not change the result because AST has no dropout.

**wav2vec 2.0 (control).** To test whether *any* large pretrained audio model would do, I added wav2vec 2.0 base
(Baevski et al., 2020). It was trained without labels on 960 hours of read English speech. I averaged its hidden
states over time and over layers and fit the same logistic regression as for frozen AST. It has similar capacity
to AST but a different pretraining domain and no labels.

**Few-shot experiment.** For k = 1, 2, 4, 8, 16 and 32 labelled clips per class, I trained only on a random
subset of k clips per class from the training folds and tested on the full test fold.
- Linear probes: repeated on all five folds with three random subsets each.
- CNN: run on fold 1 only, for time reasons, with the same total number of optimiser steps as the full run.

## 4. Results

**Table 1. 5-fold cross-validation accuracy (%). Chance is 2 %.**

| Model | Mean ± std | Folds 1–5 |
|---|---|---|
| MFCC + logistic regression | 49.1 ± 2.1 | 47.8 / 46.8 / 49.3 / 53.0 / 48.5 |
| MFCC + SVM | 50.5 ± 4.0 | 49.3 / 49.3 / 50.3 / 58.0 / 46.0 |
| MFCC + random forest | 53.2 ± 1.3 | 54.0 / 50.8 / 54.3 / 54.3 / 52.8 |
| wav2vec 2.0 frozen + linear | 66.1 ± 2.4 | 67.3 / 63.8 / 63.8 / 70.0 / 65.5 |
| CNN from scratch | 83.1 ± 1.6 | 84.3 / 81.5 / 83.0 / 85.5 / 81.5 |
| CNN from scratch + augmentation | 83.3 ± 1.3 | 83.3 / 81.8 / 83.3 / 85.8 / 82.5 |
| AST frozen + linear | 95.3 ± 1.3 | 94.3 / 97.3 / 94.5 / 96.5 / 94.0 |
| AST fine-tuned (6 epochs) | **95.9 ± 1.6** | 95.5 / 98.5 / 95.0 / 97.0 / 93.8 |

![Model comparison](figures/model_comparison.png)
*Figure 1. 5-fold accuracy per model; error bars show ± 1 standard deviation across folds.*

**Pretraining dominates.** Learning features from the spectrogram (the CNN) improves on hand-made MFCC
statistics by about 30 points. Pretrained AST features then add another 12 points, even with only a linear
classifier on top: 95.3 % versus 83.3 %. Fitting that classifier takes seconds, whereas each CNN fold took about
12 minutes to train.

**Fine-tuning barely helps.** Fine-tuning AST raised the mean by only 0.6 points. Fold by fold the change was
+1.2, +1.2, +0.5, +0.5 and −0.3, so on fold 5 the fine-tuned model was slightly worse than the frozen one. That
is within the fold-to-fold spread, and it cost about an hour of training per fold.

**The pretraining domain matters as much as pretraining itself.** wav2vec 2.0 is about as large as AST, yet it
reaches only 66.1 %. That is better than MFCCs but 17 points below a small CNN trained from scratch. Features
learned from speech, without labels, transfer poorly to dogs, rain and chainsaws; features learned from
labelled general audio transfer almost perfectly.

![Few-shot](figures/fewshot.png)
*Figure 2. Test accuracy versus labelled clips per class (log scale). Lines: frozen-feature linear probes
(5 folds × 3 random subsets). Orange points: CNN from scratch (fold 1).*

**Data efficiency.** The few-shot curves show the same gap from another angle.

| Clips per class (k) | 1 | 4 | 16 |
|---|---|---|---|
| AST frozen + linear | 79.7 % | 91.1 % | 94.4 % |
| CNN from scratch (fold 1) | — | 61.0 % | 80.3 % |
| wav2vec 2.0 | 20.3 % | 37.9 % | 57.8 % |
| MFCC | 15.3 % | 27.8 % | 42.1 % |

With **one** labelled clip per class, AST already scores 79.7 %, close to what the CNN reaches with all 32
training clips (83.3 % on the same fold).

![Learning curves](figures/learning_curves.png)
*Figure 3. CNN training loss and test accuracy per epoch, with and without augmentation (mean over folds).*

**Why augmentation did not move the final number.**
- Without augmentation, the CNN's training loss falls to 0.02 and its test accuracy levels off around epoch 45:
  it has memorised the 1,600 training clips.
- With augmentation, the training loss is still 1.58 at epoch 60. Test accuracy rises more slowly and only
  catches up at the very end, as the one-cycle schedule anneals the learning rate.
- So augmentation regularised the model, but 60 epochs was too short for it to pay off. A 150-epoch run was
  planned and dropped for time.

![Confusions](figures/confusions.png)
*Figure 4. Most-confused class pairs over all five test folds, counted in both directions:
CNN with augmentation (left) and frozen AST (right).*

**Errors.** The two models fail in different ways.
- The CNN's most common confusions include footsteps/fireworks (16 errors), hen/laughing (13) and
  coughing/laughing (7). These are short impulsive or voiced sounds that look alike on a spectrogram.
- AST's remaining errors are almost all between steady, broadband "drone" or noise textures: washing
  machine/helicopter and helicopter/airplane (8 each), washing machine/engine, and sea waves/wind (5 each).
  These pairs are hard for a human listener on a 5-second clip too.

## 5. Demo

The repository includes a Gradio app (`uv run python app.py`).
- You can upload or record audio of any length and choose the CNN, frozen AST, or (if trained locally) the
  fine-tuned AST.
- Long recordings are cut into 5 s windows with a 2.5 s hop. The app shows the top classes averaged over the
  recording and a timeline of class probabilities over time. On a 15-second recording assembled from three
  held-out clips (dog, then rain, then a siren), frozen AST recovered the three segments in order (Figure 5).
  The CNN got the dog and rain right but heard the siren as "sheep".
- For the CNN, the app also shows a Grad-CAM map over the spectrogram, highlighting which time–frequency regions
  drove the prediction. For a church-bell clip it lights up the individual bell strikes.
- A Results tab shows Table 1 and the figures.

![Demo timeline](figures/demo_timeline.png)
*Figure 5. Demo timeline for a 15 s recording (dog → rain → siren), frozen AST.*

![Demo Grad-CAM](figures/demo_gradcam.png)
*Figure 6. Demo Grad-CAM for a held-out church-bell clip (CNN, 79 % "church bells"). Orange marks the
regions that drove the prediction, which line up with the individual bell strikes.*

## 6. Working with a coding agent

I used Claude Code (Claude Opus 5.5) through the Claude desktop application as a coding agent throughout this project. Unlike a conventional chatbot, it could work directly in my repository, execute terminal commands and modify files. Claude also drafted Sections 2–5 and 7 of this report using the experiment logs.

The biggest advantage was how quickly I could turn an experimental idea into working code. Claude set up the uv environment, Git repository and audio data cache within minutes. More importantly, it contributed to the experimental design. After the initial AST result appeared surprisingly high, it suggested adding wav2vec 2.0 as a control and conducting a few-shot experiment. These additions made the project more informative because the comparison was no longer just between individual models; it also investigated the relationship between pretraining domain, labelled data availability and classification performance. Claude was effective at debugging as well, particularly when it identified a macOS hidden-file issue that caused import failures.

However, the agent was much less reliable in managing computational resources. Running two GPU jobs simultaneously pushed my Mac into swap, increasing CNN epoch times from approximately 12 seconds to between 274 and 1,075 seconds. The AST fine-tuning also stalled twice, with reported epoch durations of 105,747 and 214,246 seconds, and Claude only identified these issues after I asked it to investigate. Its initial CNN was unnecessarily large, and I ultimately had to abandon the planned 150-epoch experiment. Even pushing the code to GitHub required several attempts because of repository permissions, a token without write access and a deploy key attached to the wrong repository.

These experiences changed how I think about trusting coding agents. Code that runs successfully does not necessarily mean that an experiment is efficient or scientifically valid. I consider the predefined data splits, fold-level accuracy comparisons, training curves and AST sanity check particularly important evidence when evaluating the results, rather than relying on the agent's interpretation alone.

If I were to repeat the project, I would establish computational limits before training, benchmark smaller runs, avoid concurrent GPU jobs and monitor epoch times and memory usage more systematically. I would also define experimental controls and evaluation criteria before delegating implementation. Overall, Claude was valuable as a collaborator, particularly for implementation and exploring new ideas, but it did not replace my responsibility to evaluate the methodology, monitor the experiments and interpret the results critically.

## 7. Limitations and next steps

- **AudioSet overlap.** AudioSet and ESC-50 both draw on online audio, and AudioSet's labels cover most ESC-50
  classes, so AST's advantage may be partly familiarity rather than general skill.
- **Small test folds.** With 400 clips per fold, accuracy varies by 1–4 points from fold to fold, so differences
  smaller than about 2 points (such as fine-tuning versus the frozen probe) should not be over-read.
- **Single runs.** The CNN was trained with a single seed, and its few-shot points come from fold 1 only.
- **Under-trained CNN.** The augmented CNN was probably under-trained at 60 epochs.
- **Clean test data only.** Nothing was tested on noisy, real-world recordings.

Next steps:
- try newer audio models such as BEATs, or CLAP, which can classify from text labels with no training clips;
- distil AST into the small CNN, which runs in well under a second on a CPU and could be deployed on a device.

## References

- K. J. Piczak. ESC: Dataset for Environmental Sound Classification. *Proc. ACM Multimedia*, 2015.
  https://github.com/karolpiczak/ESC-50 (CC BY-NC 3.0).
- Y. Gong, Y.-A. Chung, J. Glass. AST: Audio Spectrogram Transformer. *Interspeech*, 2021. Checkpoint
  `MIT/ast-finetuned-audioset-10-10-0.4593`, Hugging Face.
- A. Baevski, H. Zhou, A. Mohamed, M. Auli. wav2vec 2.0: A Framework for Self-Supervised Learning of Speech
  Representations. *NeurIPS*, 2020. Checkpoint `facebook/wav2vec2-base`.
- J. F. Gemmeke et al. Audio Set: An ontology and human-labeled dataset for audio events. *ICASSP*, 2017.
- D. S. Park et al. SpecAugment. *Interspeech*, 2019.
- H. Zhang et al. mixup: Beyond Empirical Risk Minimization. *ICLR*, 2018.
- R. R. Selvaraju et al. Grad-CAM. *ICCV*, 2017.
