# PLBR-FUNSD

**An implementation of PLBR (Pseudo-Labeling Bias Rectification) for semi-supervised document key information extraction on FUNSD, using the BROS backbone.**

![Backbone](https://img.shields.io/badge/backbone-BROS-blue) ![Dataset](https://img.shields.io/badge/dataset-FUNSD-green) ![Protocols](https://img.shields.io/badge/labelled-5%25%20%7C%2010%25-orange) ![Framework](https://img.shields.io/badge/framework-PyTorch-red)

This is an independent implementation of the paper by Guo et al. (IEEE TKDE, 2024). It is not the authors' code.

> [!IMPORTANT]
> **Reproduction status.** All paper components are implemented, several through documented reinterpretations. Single-seed F1 for the full method is **57.74 (5%)** and **68.14 (10%)**, below the paper's 64.24 and 71.47. The paper's results are not reproduced. No claim is made that the paper's results are reproduced. The implementation also trains in **micro-batches of 2 documents**, which changes how some paper components are computed (see [Deviations](#implementation-decisions-and-deviations)).

## Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Methodology and mathematical formulation](#methodology-and-mathematical-formulation)
- [Training workflow](#training-workflow)
- [Dataset](#dataset)
- [Repository structure](#repository-structure)
- [Installation and usage](#installation-and-usage)
- [Experiments and results](#experiments-and-results)
- [Implementation decisions and deviations](#implementation-decisions-and-deviations)
- [Limitations](#limitations)
- [Citation, references and acknowledgements](#citation)

---

## Overview

Document key information extraction (DKIE) normally needs many labelled documents. PLBR is a teacher–student pseudo-labelling method that targets two problems the paper identifies:

1. **Context-dependent pseudo-labels** can be wrong. The **Similarity Matrix Bias Rectification (SMBR)** module adjusts them using the relationship between predictions on labelled and unlabelled data.
2. **High intra-class and low inter-class variance.** The **Dual Branch Adaptive Alignment (DBAA)** mechanism adds two alignment losses.

### Objectives

- Implement the method (Eqs. 1–25 and Algorithm 1) on FUNSD with BROS.
- Run component ablations under the 5% and 10% labelled-data protocols.
- Record every place where the printed paper is ambiguous or degenerate, and how the code resolves it.

---

## Architecture

### Original framework (from the paper)

![Fig. 2 of Guo et al.: the PLBR framework with the SMBR module and DBAA mechanism](docs/paper_fig2_framework.png)

_Reproduced from Fig. 2 of P. Guo et al., "PLBR: A Semi-Supervised Document Key Information Extraction via Pseudo-Labeling Bias Rectification," IEEE TKDE, vol. 36, no. 12, 2024, [doi:10.1109/TKDE.2024.3443928](https://doi.org/10.1109/TKDE.2024.3443928). © 2024 IEEE. This figure is not part of this repository's own work or licence._

The figure shows the method as the paper presents it. The diagram below shows what this code does.

### This Implementation

The following implementation follows the training procedure defined in the notebook's `train()` function. It illustrates how labelled and unlabelled document batches pass through the Student and EMA Teacher models, followed by SMBR, DBAA, loss computation, and parameter updates.

**Training-step workflow:**

1. **Input Preparation:** Load labelled and unlabelled document batches and generate weak and strong views.

2. **Forward Passes:** The Student processes the training views, while the EMA Teacher generates predictions from the weak view without gradient computation.

3. **SMBR:** Rectify pseudo-labels using the similarity-based refinement procedure.

4. **DBAA:** Apply intra-class and inter-class adaptive alignment.

5. **Loss Computation:** Combine supervised, unsupervised, and DBAA losses.

6. **Optimization and EMA Update:** Accumulate gradients across micro-batches, update Student parameters using Adam, and then update Teacher parameters using EMA.

Steps 2–5 repeat for each micro-batch. Gradients accumulate until the optimizer step, and the EMA Teacher is updated once after each Student optimizer update.

For the complete model architecture and component connections, refer to the **System Architecture** section above.

## System Architecture

The following diagram illustrates the implemented PLBR framework
using the BROS backbone on the FUNSD dataset.

<p align="center">
  <img src="docs/plbr_architecture.svg"
       alt="PLBR architecture on FUNSD using BROS"
       width="100%">
</p>

---

## Methodology and mathematical formulation

Equation numbers refer to the paper. The formulas below describe **what the code computes**, which differs from the printed form where marked (D1–D10).

### Notation

| Symbol     | Meaning                                            |
| ---------- | -------------------------------------------------- |
| $C = 7$    | Number of BIO classes                              |
| $P$        | Student probabilities on labelled words            |
| $P_w$      | Teacher probabilities on the weak view             |
| $P_s$      | Student probabilities on the strong view           |
| $H_w, H_s$ | Projected features of the weak and strong views    |
| $N$        | Number of aligned words in the current micro-batch |

### Encoder and heads

| Part                 | Implementation                                                                     |
| -------------------- | ---------------------------------------------------------------------------------- |
| Encoder $f$          | `jinho8345/bros-base-uncased`, revision `ca0d062e8f49e031f6eaf32fcc18be47301ce255` |
| Classifier $p_{cls}$ | Dropout followed by a linear layer, 7 outputs                                      |
| Projector $g$        | Linear(h, h) → ReLU → Linear(h, 128)                                               |
| Layout input         | Boxes `[x0, y0, x1, y1]` normalised to [0, 1] by page size                         |
| Subwords             | Only the first subword of each word carries a label and enters the losses          |

The visual content of the page image is not used. Images are read only to obtain the page size.

### EMA teacher–student

```math
\theta_T \leftarrow d\,\theta_T + (1-d)\,\theta_S,\qquad d=\min\!\left(0.99,\ \frac{t+1}{t+11}\right)
```

Here $t$ counts optimizer steps from zero. The teacher runs in evaluation mode without gradients, and it is the model that gets tested.

### Augmentation and view alignment

- **Weak:** Synonym Replacement on about 10% of words. Word count, boxes and labels are preserved.
- **Strong:** Random Insertion of about 10% extra words. An inserted word copies its left neighbour's box, is visible to attention, and is excluded from every loss.
- **Alignment:** weak and strong predictions are matched by original word index before any comparison.

### SMBR (Eqs. 1–6)

The labelled and unlabelled token sets are randomly subsampled to $M=\min(N_l, N_u)$ (D4). $L$ is the one-hot argmax of $P_w$.

```math
W^{lp}=P^{\top}L,\qquad W^{lu}=P^{\top}P_s
```

```math
W=\alpha W^{lp}+(1-\alpha)W^{lu},\qquad \alpha\sim\mathrm{Gamma}(0.6,\,0.6),\ \alpha\leftarrow\min(\alpha,1)
```

$W$ is symmetrised, its diagonal is zeroed and negative entries are clamped (D5). Then:

```math
W^{sys}=I-D^{-1/2}\,W\,D^{-1/2}
```

```math
L'=\mathrm{Normalize}\big(\max(P_w\,W^{sys},\,0)\big)
```

Eq. 6 is applied to the teacher's **soft** probabilities, not to hard labels (D1).

### DBAA: intra-class branch (Eqs. 9–16)

A queue $Q_c$ of up to 256 labelled prediction vectors is kept per class. For word $i$ and class $c$:

```math
S_{ic}=\frac{1}{T}\cdot\frac{1}{|Q_c|}\sum_{q\in Q_c}\cos(p_i,q),\qquad T=0.05
```

```math
W_{ic}=\exp\!\left(-\,r_{ic}/\epsilon\right),\qquad \epsilon=0.05
```

$r_{ic}\in[0,1]$ is the normalised descending rank of $S_{ic}$ among the words in the micro-batch, so the most similar word gets weight 1 (D3).

```math
\mathcal{L}_{intra}=\frac{1}{NC}\sum_{i=1}^{N}\sum_{c=1}^{C} W^{s}_{ic}\,\big(1-S^{s}_{ic}\big)
```

Classes with an empty queue are masked out. The weak-view term $L_w$ (Eq. 14) is computed for logging only and has no gradient (D6). Because $S$ is a cosine divided by $T$, this loss can be negative.

### DBAA: inter-class branch (Eqs. 17–21)

With $s_{ij}=\cos(H_{w,i},H_{s,j})$:

```math
\mathcal{L}_{inter}=-\frac{1}{N}\sum_{i=1}^{N} w_i \log\frac{\exp(s_{ii})}{\sum_{j=1}^{N}\exp(s_{ij})}
```

$w_i=\exp(-r_{ii}/\epsilon)$, where $r_{ii}$ is the normalised rank of the positive pair within row $i$. No temperature is applied inside the exponentials, matching the printed Eq. 21.

### Losses (Eqs. 22–25)

```math
\mathcal{L}_{dbaa}=\mathcal{L}_{intra}+\mathcal{L}_{inter}
```

```math
\mathcal{L}_{un}=-\frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{C}L'_{ic}\log P_{s,ic}
```

```math
\mathcal{L}_{total}=\mathcal{L}_{sup}+\mathcal{L}_{un}+0.2\,\mathcal{L}_{dbaa}
```

$\mathcal{L}_{sup}$ is cross-entropy on the weakly augmented labelled documents.

---

## Training workflow

1. Draw the labelled/unlabelled split (split RNG seed is `1000 + seed`).
2. For each optimizer step, take 8 labelled and up to 8 unlabelled documents.
3. Process them in **micro-batches of 2**, accumulating gradients.
4. In each micro-batch: augment, run teacher and student, push labelled predictions to the queue, run SMBR, compute the losses.
5. Clip gradients to norm 1.0, step Adam and the scheduler, then update the EMA teacher.
6. After epoch 80, evaluate the teacher on the 50 test documents.
7. Compute pseudo-label statistics on the unlabelled split (reporting only).

The labelled documents are cycled with reshuffling. No model selection or early stopping is used.

### Hyperparameters

| Setting                      | Value                                | Source                    |
| ---------------------------- | ------------------------------------ | ------------------------- |
| Optimizer                    | Adam (coupled weight decay)          | Paper                     |
| Learning rate / weight decay | 2e-5 / 1e-2                          | Paper                     |
| Batch size / epochs          | 8 / 80                               | Paper                     |
| Schedule                     | 15-epoch linear warmup, then cosine  | Paper                     |
| T, ε, λ, β                   | 0.05, 0.05, 0.2, 0.6                 | Paper                     |
| Augmentation fraction        | 0.1                                  | Implementation choice     |
| EMA decay                    | 0.99 with ramp-up                    | Implementation choice     |
| Projection size / queue size | 128 / 256                            | Implementation choice     |
| Queue pushes                 | At most 32 per class per micro-batch | Implementation choice     |
| Gradient clipping            | 1.0                                  | Implementation choice     |
| Micro-batch                  | 2                                    | Implementation choice     |
| Mixed precision              | On for CUDA                          | Implementation choice     |
| Max length                   | 512                                  | BROS limit                |
| Seed                         | 1                                    | The paper averages 5 runs |

---

## Dataset

[FUNSD](https://guillaumejaume.github.io/FUNSD/) is a dataset of noisy scanned forms with entities labelled `question`, `answer`, `header` or `other`.

| Property (as recorded in the implementation report) |          Train |           Test |
| --------------------------------------------------- | -------------: | -------------: |
| Documents                                           |            149 |             50 |
| Words after cleaning                                |         21,888 |          8,707 |
| Empty-text words dropped                            |            624 |            266 |
| Entities dropped (no usable word)                   |            152 |             62 |
| Subwords per document (min / median / max)          | 49 / 208 / 658 | 45 / 250 / 659 |

### Labels

| Entity type | Tags                       |
| ----------- | -------------------------- |
| Header      | `B-HEADER`, `I-HEADER`     |
| Question    | `B-QUESTION`, `I-QUESTION` |
| Answer      | `B-ANSWER`, `I-ANSWER`     |
| Other       | `O`                        |

### Splits

| Protocol | Labelled | Unlabelled | Steps per epoch |
| -------- | -------: | ---------: | --------------: |
| 5%       |        7 |        142 |              18 |
| 10%      |       15 |        134 |              17 |

The 5% set is a subset of the 10% set for the same seed, and all ablations share the split. Training views are truncated at 512 tokens. Evaluation uses non-overlapping windows so that long documents are fully scored.

### Expected directory layout

```text
dataset/funsd/
├── training_data/
│   ├── annotations/    # *.json
│   └── images/         # *.png
└── testing_data/
    ├── annotations/
    └── images/
```

### Obtaining the data and redistribution

The dataset is **not distributed with this repository**. Download it from the [official FUNSD page](https://guillaumejaume.github.io/FUNSD/) and accept its [terms of use](https://guillaumejaume.github.io/FUNSD/work/):

- Use is limited to non-commercial, research and educational purposes.
- Licensees must be at least 18.
- The images come from RVL-CDIP and are subject to copyright. The terms make users responsible for any clearances needed.
- The terms reviewed for this README grant no explicit right to redistribute the files.

On Kaggle, the notebook looks for the data under `/kaggle/input/`. If it is not found there or in the work directory, the notebook downloads it. It does **not** search `dataset/funsd/` in this repository. To use a local copy, change the data-loading cell:

```python
DATA_ROOT = "../dataset/funsd"   # relative to notebooks/
```

---

## Repository structure

```text
PLBR-FUNSD/
├── README.md
├── .gitignore
├── dataset/funsd/                  # local only, not committed
│   ├── training_data/
│   └── testing_data/
│       ├── annotations/
│       └── images/
├── docs/
│   ├── plbr_architecture.svg
│   └── paper_fig2_framework.png
├── notebooks/
│   └── PLBR_FUNSD_Implementation.ipynb
├── paper/
│   └── PLBR_Implementation_Report.pdf
└── results/
    ├── experiments/                # 12 files: bros_<ratio>pct_<run>_s1.json
    ├── figures/
    │   ├── __results___38_0.png    # loss curves, 10%
    │   └── __results___39_2.png    # confusion matrix, full, 10%
    ├── splits/
    │   ├── split_5pct_seed1.json
    │   └── split_10pct_seed1.json
    └── results_summary.csv
```

`paper/` holds the implementation report, not the published paper.

The notebook writes new outputs to `/kaggle/working/` (or `./work/` elsewhere), not to `results/`:

```text
work/
├── splits/split_<ratio>pct_seed<seed>.json
├── ckpt/<tag>/last.pt              # deleted once a run finishes
├── results/<tag>.json
└── results_summary.csv
```

The run tag is `<backbone>_<ratio>pct_<ablation>_s<seed>`.

---

## Installation and usage

### Requirements

- Python 3 (the notebook metadata records 3.13.16)
- CUDA GPU (CPU execution is impractical at the full configuration)
- Internet access for the BROS checkpoint, FUNSD and WordNet, unless they are already available locally

```text
torch
transformers      # must include BrosModel
seqeval
nltk
numpy
pandas
matplotlib
Pillow
jupyter
```

The exact library versions of the training run were not recorded. The report's CPU verification environment used `transformers 5.27.1`, `seqeval 1.2.2`, `nltk 3.10.4` and `torch 2.16.0+cpu`.

### Run on Kaggle (recommended)

1. Upload `notebooks/PLBR_FUNSD_Implementation.ipynb`.
2. Enable a GPU and internet access in the notebook settings.
3. Optionally attach the FUNSD dataset.
4. Run all cells. The memory probe runs one micro-batch before training.

### Run locally

```bash
git clone https://github.com/<your-username>/PLBR-FUNSD.git
cd PLBR-FUNSD
python -m venv .venv && source .venv/bin/activate
pip install torch transformers seqeval nltk numpy pandas matplotlib Pillow jupyter
jupyter notebook notebooks/PLBR_FUNSD_Implementation.ipynb
```

### Controlling experiments

Edit the run cell:

```python
PROTOCOLS = [0.05, 0.10]
RUNS      = ["base", "smbr", "intra", "inter", "dbaa", "full"]
SEEDS     = [1]          # the paper averages five runs
```

A run whose results JSON already exists is skipped. The file name does not encode settings such as `micro_batch` or the interpretation switches, so **delete or move old results after changing the configuration**.

---

## Experiments and results

### Ablation configurations

| Run     | SMBR | Intra | Inter | Paper counterpart |
| ------- | :--: | :---: | :---: | ----------------- |
| `base`  |  –   |   –   |   –   | Table III, n=0    |
| `smbr`  |  ✓   |   –   |   –   | Table III, n=3    |
| `intra` |  –   |   ✓   |   –   | None              |
| `inter` |  –   |   –   |   ✓   | None              |
| `dbaa`  |  –   |   ✓   |   ✓   | None              |
| `full`  |  ✓   |   ✓   |   ✓   | Table III, n=5    |

### Metrics

- **Primary:** entity-level precision, recall and F1 (`seqeval`).
- **Secondary:** word-level accuracy, pseudo-label accuracy and confidence, SMBR diagnostics.
- **Confusion matrix:** word-level, over the four entity types, row-normalised.

### Original paper results (not produced by this repository)

BROS on FUNSD, mean ± standard deviation over 5 runs (Table I):

| Method           | Labelled data |    Precision |       Recall |           F1 |
| ---------------- | ------------- | -----------: | -----------: | -----------: |
| Fully supervised | 100%          | 81.16 ± 0.33 | 85.02 ± 0.32 | 83.05 ± 0.26 |
| PLBR             | 5%            | 60.89 ± 0.18 | 68.23 ± 0.27 | 64.24 ± 0.38 |
| PLBR             | 10%           | 72.24 ± 0.15 | 70.97 ± 0.14 | 71.47 ± 0.18 |

Ablation at 10% labelled data (Table III):

|   n | Labelled-unlabelled matrix | Labelled-pseudo matrix | Intra | Inter |    F1 |
| --: | :------------------------: | :--------------------: | :---: | :---: | ----: |
|   0 |                            |                        |       |       | 62.18 |
|   1 |             ✓              |                        |       |       | 64.38 |
|   2 |             ✓              |                        |   ✓   |       | 66.05 |
|   3 |             ✓              |           ✓            |       |       | 69.61 |
|   4 |             ✓              |           ✓            |   ✓   |       | 70.49 |
|   5 |             ✓              |           ✓            |   ✓   |   ✓   | 71.47 |

### Results from this implementation

All values are taken from the 12 per-run JSON files in [`results/experiments/`](results/experiments/) and match [`results/results_summary.csv`](results/results_summary.csv). They are **single-seed (seed 1)** results with BROS, 80 epochs and `micro_batch=2`.

#### Entity-level precision, recall and F1 (test set)

| Run     |  5% P |  5% R | 5% F1 | 10% P | 10% R | 10% F1 |
| ------- | ----: | ----: | ----: | ----: | ----: | -----: |
| `base`  | 54.56 | 55.06 | 54.81 | 64.28 | 71.87 |  67.86 |
| `smbr`  | 61.92 | 50.30 | 55.51 | 64.57 | 69.87 |  67.12 |
| `intra` | 55.52 | 55.66 | 55.59 | 63.21 | 71.97 |  67.31 |
| `inter` | 55.38 | 55.16 | 55.27 | 63.93 | 72.82 |  68.09 |
| `dbaa`  | 57.03 | 55.61 | 56.31 | 64.74 | 73.62 |  68.90 |
| `full`  | 61.78 | 54.20 | 57.74 | 64.90 | 71.72 |  68.14 |

| Run     | 5% ΔF1 vs `base` | 10% ΔF1 vs `base` |
| ------- | ---------------: | ----------------: |
| `smbr`  |            +0.70 |             -0.75 |
| `intra` |            +0.78 |             -0.56 |
| `inter` |            +0.46 |             +0.22 |
| `dbaa`  |            +1.50 |             +1.04 |
| `full`  |            +2.94 |             +0.28 |

- At 5%, `full` has the highest F1 (57.74).
- At 10%, `dbaa` has the highest F1 (68.90). `full` is +0.28 over `base`, and `smbr` and `intra` are below it.
- With one seed, differences of about a point should not be treated as established component effects.

#### Comparison with the paper (F1)

| Configuration | Labelled | Paper (5-run mean) | This implementation (1 seed) | Difference |
| ------------- | -------- | -----------------: | ---------------------------: | ---------: |
| `base`        | 10%      |              62.18 |                        67.86 |      +5.68 |
| `smbr`        | 10%      |              69.61 |                        67.12 |      -2.49 |
| `full`        | 5%       |              64.24 |                        57.74 |      -6.50 |
| `full`        | 10%      |              71.47 |                        68.14 |      -3.33 |

The paper's results are **not reproduced**: `full` is lower at both ratios, while `base` is higher than the paper's. The cause has not been isolated. Candidates to test include micro-batching, the D1–D10 choices and seed variance.

#### Entity-level F1 by class

| Run     | 5% Header | 5% Question | 5% Answer | 10% Header | 10% Question | 10% Answer |
| ------- | --------: | ----------: | --------: | ---------: | -----------: | ---------: |
| `base`  |     34.58 |       63.98 |     46.47 |      35.20 |        69.69 |      70.17 |
| `smbr`  |     33.64 |       66.20 |     43.98 |      33.33 |        68.58 |      70.40 |
| `intra` |     34.78 |       64.76 |     47.94 |      35.82 |        69.32 |      69.52 |
| `inter` |     34.12 |       64.44 |     47.10 |      36.59 |        69.11 |      71.07 |
| `dbaa`  |     30.70 |       65.31 |     49.09 |      36.98 |        70.29 |      71.86 |
| `full`  |     32.77 |       66.23 |     50.65 |      34.93 |        69.49 |      71.96 |

Header is the weakest class in every run (119 test entities).

#### Word-level and pseudo-label accuracy

| Run     | 5% word acc. | 5% pseudo-label acc. | 10% word acc. | 10% pseudo-label acc. |
| ------- | -----------: | -------------------: | ------------: | --------------------: |
| `base`  |        57.79 |                67.07 |         69.82 |                 73.58 |
| `smbr`  |        64.53 |                65.44 |         73.94 |                 75.22 |
| `intra` |        64.16 |                67.83 |         70.71 |                 74.86 |
| `inter` |        57.83 |                67.03 |         69.96 |                 73.97 |
| `dbaa`  |        67.24 |                68.40 |         70.16 |                 74.52 |
| `full`  |        65.03 |                66.03 |         73.69 |                 74.65 |

Pseudo-label accuracy is measured after training, with the final teacher on the unlabelled documents. It is not the accuracy of the labels used during training.

#### SMBR behaviour

Across the four SMBR runs, mean α was about 0.56 and about 34% of Gamma samples were clamped. Eq. 6 changed about 33–36% of pseudo-labels in the first epoch and about 4% on average over training. The rate fell below 1% by epoch 15 and was under 0.05% in the final epoch. No class had zero degree.

At 5%, the SMBR runs (`smbr`, `full`) trade recall for precision relative to `base` and classify far more words as `O`.

---

### Training curves (10% protocol)

![Total, unsupervised and DBAA losses over 80 epochs for six ablations](results/figures/__results___38_0.png)

_Figure 1. Training losses from this implementation._

- Total loss and $L_{un}$ fall steeply early on and flatten in the later epochs.
- In the `smbr` and `full` runs, $L_{un}$ starts to drop a few epochs later than in the others.
- $L_{dbaa}$ is zero when both branches are off, negative for `intra` alone, and positive whenever the inter-class branch is on.

These curves show optimisation behaviour only. Loss values **cannot be used to rank the configurations**, because they sum different terms and SMBR runs train on soft rather than hard targets.

### Confusion matrix (`full`, 10% labelled)

![Row-normalised confusion matrix for full PLBR at 10% labelled data](results/figures/__results___39_2.png)

_Figure 2. Word-level test confusion matrix from this implementation (single seed)._

| True type | Correct | Largest confusion              |
| --------- | ------: | ------------------------------ |
| Answer    |    0.89 | Other (0.07)                   |
| Other     |    0.70 | Answer (0.21)                  |
| Question  |    0.68 | Answer (0.14) and Other (0.14) |
| Header    |    0.63 | Question (0.21)                |

These are per-type word-level recalls. They are **not** F1 scores and should not be compared with the paper's F1 values.

#### Diagonal of the confusion matrix for all runs

| Run     | Labelled | Header | Question | Answer | Other |
| ------- | -------- | -----: | -------: | -----: | ----: |
| `base`  | 5%       |   0.51 |     0.57 |   0.94 |  0.28 |
| `smbr`  | 5%       |   0.48 |     0.55 |   0.69 |  0.90 |
| `intra` | 5%       |   0.53 |     0.55 |   0.92 |  0.54 |
| `inter` | 5%       |   0.46 |     0.56 |   0.94 |  0.30 |
| `dbaa`  | 5%       |   0.53 |     0.56 |   0.88 |  0.71 |
| `full`  | 5%       |   0.55 |     0.55 |   0.67 |  0.90 |
| `base`  | 10%      |   0.54 |     0.67 |   0.90 |  0.56 |
| `smbr`  | 10%      |   0.57 |     0.67 |   0.87 |  0.75 |
| `intra` | 10%      |   0.60 |     0.68 |   0.90 |  0.58 |
| `inter` | 10%      |   0.54 |     0.69 |   0.89 |  0.54 |
| `dbaa`  | 10%      |   0.59 |     0.70 |   0.89 |  0.53 |
| `full`  | 10%      |   0.63 |     0.68 |   0.89 |  0.70 |

---

## Qualitative Results (FUNSD, 10% Labeled Data)

Side-by-side comparison of **Ground Truth** vs. **PLBR-BROS (EMA Teacher)** predictions on the FUNSD test set.  
Color legend: **HEADER** (orange), **QUESTION** (blue), **ANSWER** (green), **OTHER** (gray), **Misclassified** (red border).

### Sample 40 — Purchase Requisition (`87147607`, 16/204 words misclassified, ~92.2% word accuracy)
![Sample 40 Prediction](results/working_fig/bros_10pct_full_s2_demo_sample40.png)

### Sample 0 — Fax Cover Sheet (Failure Mode: long disclaimer paragraph)
![Sample 0 Prediction](results/working_fig/bros_10pct_full_s2_demo_sample0.png)

## Implementation decisions and deviations

### Micro-batching

`Config.micro_batch = 2` splits each batch of 8 into chunks of 2 documents. Only the gradient step uses the full batch. This has these effects:

- SMBR builds its similarity matrix from 2 labelled and 2 unlabelled documents at a time.
- Intra-class ranking and the inter-class contrastive denominator cover only those words.
- The queue is updated after every micro-batch.
- Chunk losses are averaged equally, regardless of their word counts.

This is **not equivalent** to computing the method over a batch of 8. It is not listed in the notebook's `DEVIATIONS` (D1–D10), and the audit cell checks `batch_size` but not `micro_batch`. Setting `micro_batch=8` computes the full batch at once, at a higher memory cost that has not been measured.

### Documented deviations (D1–D10)

| ID  | Issue in the paper                                                    | Resolution                                 | Switch               |
| --- | --------------------------------------------------------------------- | ------------------------------------------ | -------------------- |
| D1  | Eq. 6 cannot change the argmax of a hard one-hot label                | Apply it to soft teacher probabilities     | `smbr_soft_guidance` |
| D2  | A Gamma(0.6, 0.6) sample can exceed 1                                 | Clamp α to [0, 1]                          | `alpha_clamp`        |
| D3  | `exp(-sort(S)/ε)` is ambiguous and literal readings invert the intent | Normalised descending rank                 | `rank_normalize`     |
| D4  | Eqs. 1–2 need equal token counts                                      | Random subsampling to M                    | –                    |
| D5  | Eq. 5 needs a symmetric, zero-diagonal matrix                         | Symmetrise, zero diagonal, clamp negatives | –                    |
| D6  | Eq. 16 note and Fig. 2 disagree on the gradient path                  | Follow Fig. 2                              | –                    |
| D7  | Inserted words have no labels                                         | Exclude from losses                        | –                    |
| D8  | Some documents exceed 512 tokens                                      | Truncate in training, window in testing    | `max_len`            |
| D9  | Some hyperparameters are unstated                                     | Chosen values listed above                 | Config fields        |
| D10 | Label granularity and metric type are unstated                        | 7 BIO tags, entity-level F1                | –                    |

The D10 metric choice was inferred by matching the paper's fully supervised rows to published entity-level figures. This notebook does not run a fully supervised baseline.

Two ambiguous points are kept literal, with optional alternatives: `intra_positive_only=False` (Eqs. 14–15 sum over all classes) and `inter_exclude_same_class=False` (Eq. 21 uses the whole row).

### Inconsistencies noted in the paper

- The 10% FUNSD score with both SMBR matrices appears as 69.61 (Table III), 69.57 (Tables IV and V) and 69.32 (Table VI).
- The text credits DBAA with +1.86 "over the base model". That number equals 71.47 − 69.61, the gain over the SMBR configuration, not over n=0.

### Differences from the implementation report

The report (dated 22 December 2026) does not fully match the submitted notebook. **Where they differ, this README follows the notebook.**

| Report says                                   | Notebook or figures show                                                                                              |
| --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Gradient accumulation is not used             | `micro_batch = 2` with gradient accumulation                                                                          |
| Notebook is `plbr-funsd-bros.ipynb`, 42 cells | `PLBR_FUNSD_Implementation.ipynb` (supplied for this README as `plbr-bros_final_code.ipynb`), 44 cells                |
| Memory probe uses the 8 longest documents     | It uses `micro_batch` (2) documents                                                                                   |
| Never run at paper settings on a GPU          | All 12 result files record 80 epochs with mixed precision, about 24–25 minutes per run; the GPU model is not recorded |
| Checkpoints remain under `ckpt/`              | The run cell deletes them after each run                                                                              |

The report's verification checks (BROS reference output, alignment tests, reduced-configuration run) are its own claims. Their logs are not part of the submitted files.

---

## Limitations

- The full method scores below the paper's values, and the cause has not been isolated.
- Only seed 1 is configured, so there is no variance estimate.
- Micro-batching changes the statistics used by SMBR and DBAA.
- D1 is a reconstruction. The authors' actual code may differ.
- The `smbr` versus `base` comparison mixes the effect of SMBR with the effect of soft targets. A soft-label control run is needed to separate them.
- Resuming an interrupted run is **not bit-exact**: the local data-order and augmentation RNG and the labelled-document cycle are not checkpointed.
- Checkpoints are deleted after each finished run, so trained weights are not kept.
- The LayoutLM / LayoutLMv2 options are untested. The `layoutlmv2` option loads `LayoutLMModel`, so it is not a LayoutLMv2 implementation.
- CORD and XFUNSD are not implemented.

### Next steps

1. Rerun `base` and `full` with `micro_batch=8` to measure the effect of micro-batching.
2. Keep micro-batch 2 results labelled as a separate variant.
3. Add a soft-label control and seeds 2–5.
4. Record library versions and GPU model.

---

## Citation

```bibtex
@article{guo2024plbr,
  author  = {Guo, Pengcheng and Song, Yonghong and Wang, Boyu and Liu, Jiaohao and Zhang, Qi},
  title   = {{PLBR}: A Semi-Supervised Document Key Information Extraction via Pseudo-Labeling Bias Rectification},
  journal = {IEEE Transactions on Knowledge and Data Engineering},
  volume  = {36},
  number  = {12},
  pages   = {9025--9036},
  year    = {2024},
  doi     = {10.1109/TKDE.2024.3443928}
}
```

## References

1. P. Guo, Y. Song, B. Wang, J. Liu, and Q. Zhang, "PLBR: A semi-supervised document key information extraction via pseudo-labeling bias rectification," _IEEE TKDE_, 36(12), 9025–9036, 2024. [DOI](https://doi.org/10.1109/TKDE.2024.3443928)
2. T. Hong et al., "BROS: A pre-trained language model focusing on text and layout for better key information extraction from documents," _AAAI_, 2022.
3. G. Jaume, H. K. Ekenel, and J.-P. Thiran, "FUNSD: A dataset for form understanding in noisy scanned documents," _ICDAR Workshops_, 2019.
4. A. Tarvainen and H. Valpola, "Mean teachers are better role models," _NeurIPS_, 2017.
5. J. Wei and K. Zou, "EDA: Easy data augmentation techniques for boosting performance on text classification tasks," _EMNLP-IJCNLP_, 2019.
6. K. Sohn et al., "FixMatch: Simplifying semi-supervised learning with consistency and confidence," _NeurIPS_, 2020.

## Acknowledgements

Thanks to the authors of PLBR, BROS, FUNSD and EDA, and to the maintainers of PyTorch, Hugging Face Transformers, seqeval, NLTK and WordNet.

## Implementation and Documentation

Uttam Kumar Singh
