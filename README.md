# Building a GPT-Style LLM from Scratch on the Harry Potter Books

A decoder-only transformer language model, implemented and trained from scratch in PyTorch on a text corpus built from the seven Harry Potter books. The repository is also a small research study: it contains the code, the cleaned corpus, and training logs and plots from controlled experiments that vary the learning rate, training length, depth, number of attention heads, and which components of the transformer block are present.

The aim is understanding, not state-of-the-art performance. By training a small model on a single familiar text and changing one thing at a time, the experiments show how each design choice affects convergence, overfitting and the quality of generated text.

> **Educational project.** Models here are tiny and heavily overfit. Generated text is imitation of the training corpus, not original writing, and can reproduce passages from it.

---

## Table of contents

1. [Highlights](#highlights)
2. [Dataset](#dataset)
3. [Model architecture](#model-architecture)
4. [Training setup](#training-setup)
5. [Experiments and results](#experiments-and-results)
6. [Qualitative findings](#qualitative-findings)
7. [Repository contents](#repository-contents)
8. [How to run](#how-to-run)
9. [Data and copyright](#data-and-copyright)
10. [Acknowledgements and licence](#acknowledgements-and-licence)

---

## Highlights

- **Everything from scratch:** tokenised corpus, GPT-style model, training loop and generation, with no pretrained weights.
- **Five experiment groups:** learning rate, epochs, transformer depth, attention heads, and ablation of FFN / LayerNorm / residual connections. Each has raw logs (with a generated sample at every epoch) and a comparison plot.
- **Every configuration overfits.** Validation loss reaches its minimum within the first ~3 to 17 epochs and then rises while training loss keeps falling, so early stopping is the single most useful intervention.
- **Learning rate matters most.** Across the three learning rates tested, final validation loss differs by about 1.9 nats, a larger spread than changing depth (1 to 7 layers) or head count (1 to 8 heads).
- **Not all components are equal.** Removing LayerNorm gives NaN losses from the first epoch, removing residual connections stops learning entirely, and removing the FFN reduces capacity but still trains.

---

## Dataset

The corpus is all seven Harry Potter books, concatenated in order from *Philosopher's Stone* to *Deathly Hallows* into one file, `harry_potter.txt` (about 6.8 MB). The raw books were taken from a public Kaggle dataset (see [Acknowledgements](#acknowledgements-and-licence)) with one `.txt` file per book.

`dataset.py` builds the corpus. The raw files contained artefacts that the model would otherwise learn as if they were language, so it:

1. Removes the per-page header lines (for example `Page | 3 Harry Potter and the Goblet of Fire - J.K. Rowling`) with a regular expression.
2. Removes stray `/` characters left by page markers at the start of sections.
3. Collapses runs of three or more newlines to two.
4. Concatenates the cleaned books into a single file.

Some header text still leaks into early-training generations (see [Qualitative findings](#qualitative-findings)).

---

## Model architecture

A decoder-only (GPT-style) transformer trained for next-token prediction.

| Component | Setting |
|---|---|
| Embedding size (`d_model`) | 256 |
| Positional encoding | Learned positional embedding added to token embedding |
| Attention heads | 4 (head dimension 64) in the experiment configurations |
| Feed-forward network | 256 -> 1024 -> 256 with GELU (4x expansion) |
| Normalisation | Pre-norm LayerNorm before attention and FFN |
| Residual connections | Around both attention and FFN sub-layers |
| Output | Final LayerNorm, then a linear head from 256 to vocabulary size |
| Number of blocks | See the note below |

Each block is: `LayerNorm -> multi-head causal self-attention -> residual add -> LayerNorm -> FFN -> residual add`.

> **TODO (maintainers): confirm the baseline layer and head count.** The write-up for this project is inconsistent about the baseline: the prose says 12 layers and 12 heads, but the architecture diagram, the depth experiment, the head experiment and the ablations all use 4 heads (head dimension 64), and the head and ablation experiments use 4 layers. 256 is also not divisible by 12 heads. Check the notebook configuration and replace this note with the real values.

---

## Training setup

| Setting | Value |
|---|---|
| Objective | Autoregressive next-token prediction |
| Loss | Cross-entropy |
| Optimiser | AdamW |
| Weight decay | 0.1 |
| Batch size | 2 |
| Baseline epochs | 50 |
| Baseline learning rate | 4e-4 |
| Monitoring | Training and validation loss at intervals, plus a generated sample from the prompt `Harry looked at` (max 50 new tokens) |
| Hardware | NVIDIA GeForce RTX 4050 Laptop-class GPU (6 GB VRAM), CUDA, local machine |
| Framework | PyTorch |

The baseline run took about 435 minutes (roughly 7.3 hours) for 50 epochs, covering about 8 x 10^7 tokens seen.

> **TODO (maintainers): add the tokenizer** (type and vocabulary size), the context length, and the train/validation split. They are not stated in the write-up, so they are not documented here.

---

## Experiments and results

All experiments train for 50 epochs on the same corpus (except Experiment 1b, which varies the number of epochs) and change one factor at a time. Raw per-epoch logs are in the `exp*_*.txt` files, and each experiment has a comparison plot. Losses are cross-entropy in nats.

### Baseline

Training loss falls from about 8 to about 0.3. Validation loss bottoms out early (around epoch 10 to 12) and then climbs to roughly 4.6 by epoch 50, a gap of about 4.3 nats. Samples show correct names, dialogue formatting and sentence structure but little real coherence, for example "the castle that I've got you."

See `baseline.txt` and `baseline_loss-plot.pdf`.

### Experiment 1a: learning rate

| LR | Epoch 1 val | Best val | Final train | Final val | Behaviour |
|---|---:|---:|---:|---:|---|
| 0.0001 | 3.65 | about 3.29 (epoch 4) | 0.056 | 5.36 | Fastest memorisation, worst generalisation, most fluent-looking text |
| 0.001 | 4.15 | **3.19 (epoch 17)** | 1.53 | **3.47** | Best generalisation, but one loss spike at epoch 41 (4.40) before recovering |
| 0.01 | 5.63 | about 4.28 (epoch 32) | 5.30 | 5.61 | Diverged: no learning, output is whitespace and garbage characters |

Logs: `exp1a_LR-0.0001.txt`, `exp1a_LR-0.001.txt`, `exp1a_LR-0.01.txt`. Plot: `exp1a_comparison.png`.

### Experiment 1b: number of epochs

Runs of 1, 5, 10 and 25 epochs. Logs: `exp1b_Epochs-1.txt`, `exp1b_Epochs-5.txt`, `exp1b_Epochs-10.txt`, `exp1b_Epochs-25.txt`. Plot: `exp1b_epochs_comparison.png`.

> **TODO (maintainers):** add a short results summary for this experiment; it is not covered in the written report.

### Experiment 2: transformer depth

d_model 256, 4 heads, LR 4e-4, 50 epochs.

| Layers | Final train | Final val | Best val (epoch) | Train-val gap |
|---:|---:|---:|---:|---:|
| 1 | 0.685 | **4.268** | 3.50 (5) | 3.58 |
| 3 | 0.449 | 4.460 | 3.40 (3) | 4.01 |
| 5 | 0.396 | 4.400 | 3.34 (4) | 4.00 |
| 7 | **0.319** | 4.502 | 3.26 (4) | 4.18 |

Deeper models drive training loss lower but generalise slightly worse at 50 epochs. Every depth reaches its best validation loss within the first 3 to 5 epochs.

Logs: `exp2_Layers-1.txt`, `exp2_Layers-3.txt`, `exp2_Layers-5.txt`, `exp2_Layers-7.txt`. Plot: `Exp2_comparison.png`.

### Experiment 3: attention heads

d_model 256, 4 layers, LR 4e-4. Head dimension is 256, 128, 64 and 32 for 1, 2, 4 and 8 heads.

| Heads | Best val (epoch) | Final train | Final val |
|---:|---:|---:|---:|
| 1 | **3.239 (9)** | 0.361 | 4.651 |
| 2 | 3.262 (9) | 0.343 | 4.891 |
| 4 | 3.257 (9) | 0.333 | 4.656 |
| 8 | 3.306 (6) | **0.274** | 4.804 |

All head counts overfit. More heads lowers training loss faster, and 8 heads starts overfitting earliest. All multi-head runs show a sharp one-epoch drop in training loss around epoch 8 that the 1-head run lacks; this is observed here but its cause is not established.

Logs: `exp3_Heads-1.txt`, `exp3_Heads-2.txt`, `exp3_Heads-4.txt`, `exp3_Heads-8.txt`. Plot: `exp3_Comparison.png`.

### Experiment 4: ablations

d_model 256, 4 layers, 4 heads, LR 4e-4, 50 epochs. One component removed at a time.

| Configuration | Final train | Final val | Outcome |
|---|---:|---:|---|
| Full model (baseline) | about 0.3 | about 4.6 | Overfits, but produces coherent-looking text |
| No FFN | 0.460 | 4.356 | Still learns, with lower capacity; repetition loops and a recurring placeholder phrase |
| No residual connections | 6.186 | 6.061 | No learning: loss stays near 6, output is whitespace |
| No LayerNorm | NaN | NaN | Immediate numerical divergence; output is `!!!!!...` |

Removing LayerNorm breaks numerical stability, removing residuals blocks learning, and removing the FFN only reduces capacity. The No-FFN model's lower final validation loss is explained by it being unable to overfit as far, not by it being a better model.

Logs: `exp4_No_FFN.txt`, `exp4_No_LayerNorm.txt`, `exp4_No_Residual_Connections.txt`. Plot: `exp4_ablation_comparison.png`.

---

## Qualitative findings

Beyond loss curves, the per-epoch generations show what the model absorbs:

- **Memorisation.** Low-loss models reproduce passages from the books almost verbatim. Higher-capacity models (more heads or layers) memorise earlier.
- **Character voice.** Dialect and tone are picked up, such as a character's dropped letters and contractions, and a quiet, philosophical tone for a rarely appearing character.
- **Character conflation.** Some multi-head runs blend two characters into one name.
- **Header leakage.** Early epochs and low-capacity runs sometimes emit the book-title header that survived cleaning. It disappears as training progresses.
- **Hallucinated detail.** Deeper models invent plausible but non-existent objects ("hooting briefcase"), recombining learned patterns without grounding.
- **Degenerate output.** Failed runs show characteristic signatures: whitespace only, a single repeated token, or looping phrases.

---

## Repository contents

```
.
|-- Copy_of_Live_LLMScratch_Final_(2).ipynb   Full implementation: model, training loop, experiments, evaluation
|-- dataset.py                                Cleans the raw book files and builds harry_potter.txt
|-- harry_potter.txt                          Cleaned, concatenated training corpus (~6.8 MB)
|-- Build_LLM_Scratch_Assignment_23_April.pdf Original assignment brief
|-- baseline.txt, baseline_loss-plot.pdf      Baseline logs and loss curve
|-- exp1a_LR-*.txt, exp1a_comparison.png      Experiment 1a: learning rate
|-- exp1b_Epochs-*.txt, exp1b_epochs_comparison.png   Experiment 1b: epochs
|-- exp2_Layers-*.txt, Exp2_comparison.png    Experiment 2: depth
|-- exp3_Heads-*.txt, exp3_Comparison.png     Experiment 3: attention heads
|-- exp4_No_*.txt, exp4_ablation_comparison.png   Experiment 4: ablations
`-- README.md
```

Each `.txt` log contains training and validation loss for every epoch along with the text generated from the prompt `Harry looked at`.

---

## How to run

### Environment

Python 3.10 or newer and a CUDA-capable GPU are recommended. Install the libraries imported at the top of the notebook; typically:

```bash
pip install torch numpy matplotlib tqdm
```

> **TODO (maintainers):** list the exact dependencies (including any tokenizer library) from the notebook's import cell.

### Rebuild the corpus (optional)

`harry_potter.txt` is already included. To rebuild it from raw book files, place the seven `.txt` files where `dataset.py` expects them (check the paths at the top of the script) and run:

```bash
python dataset.py
```

### Train and experiment

Open `Copy_of_Live_LLMScratch_Final_(2).ipynb` in Jupyter, VS Code or Colab and run it top to bottom. The notebook trains the baseline and exposes the settings that the experiments vary (learning rate, epochs, layers, heads, and component ablations). Change one setting per run to reproduce an experiment. With a 6 GB GPU, keep the batch size small (the baseline uses 2).


---

## Data and copyright

The Harry Potter books are copyrighted works. The corpus in this repository is included only for educational, non-commercial study of language-model training. Do not redistribute it or use it to build commercial products. If you fork this project, consider removing `harry_potter.txt` and rebuilding it locally from books you legitimately own. Models trained on it can reproduce passages from the books verbatim.

---

## Acknowledgements and licence

- Raw book text came from a public Kaggle dataset of the Harry Potter books by Rupanshu Kapoor (one `.txt` file per book).
- The architecture follows the standard GPT-style decoder-only design.
- The training notebook builds on a course-provided "LLM from scratch" starting point.

