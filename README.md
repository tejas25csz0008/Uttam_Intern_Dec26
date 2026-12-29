# Semi-Supervised Document Key Information Extraction on FUNSD

[![Dataset](https://img.shields.io/badge/dataset-FUNSD-2ea44f)](https://guillaumejaume.github.io/FUNSD/)
[![Framework](https://img.shields.io/badge/framework-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Paper 1](https://img.shields.io/badge/Paper%201-PLBR%20%28BROS%29-blue)](Paper_1_PLBR/README.md)
[![Paper 2](https://img.shields.io/badge/Paper%202-CMSS--SRE%20%28LayoutLMv3%29-6f42c1)](Paper_2_CMSS_SRE/README.md)
[![Type](https://img.shields.io/badge/type-Independent%20Reimplementations-lightgrey)](#reproduction-status)

This repository contains independent, FUNSD-only PyTorch implementations of two semi-supervised Document Key Information Extraction (DKIE) papers by Guo et al.:

1. **PLBR** ([`Paper_1_PLBR/`](Paper_1_PLBR/README.md)) — *Standard (closed-set) semi-supervised DKIE* using **BROS**.
2. **CMSS-SRE** ([`Paper_2_CMSS_SRE/`](Paper_2_CMSS_SRE/README.md)) — *Class-missing semi-supervised DKIE* using **LayoutLMv3**.

Neither folder contains the authors' official code. Both sub-projects document every deviation from the published papers, save per-run JSON logs and figures, and report measured results candidly.

> [!IMPORTANT]
> **Reproduction status.** Neither paper's published numbers are reproduced here.
> - **PLBR (Paper 1):** Single-seed entity F1 is **57.74** (5% labelled) and **68.14** (10% labelled), below the paper's 5-run means of **64.24** and **71.47**.
> - **CMSS-SRE (Paper 2):** Full SRE discovers the never-labelled `HEADER` class (**23.34 ± 6.19** entity F1 vs. **0.00** supervised-only), but overall entity F1 (**74.55 ± 3.71**) is below the 5% supervised-only baseline (**83.01 ± 0.30**), and `HEADER` F1 is below the paper's **40.34**.
>
> See each paper's full README for detailed analyses, deviations, and limitations.

---

## Contents

- [Papers Covered](#papers-covered)
- [Side-by-Side Comparison](#side-by-side-comparison)
- [Shared Dataset: FUNSD](#shared-dataset-funsd)
- [Repository Structure](#repository-structure)
- [Headline Results](#headline-results)
- [Quick Start](#quick-start)
- [Visual Highlights](#visual-highlights)
- [Key Deviations and Caveats](#key-deviations-and-caveats)
- [Citations and References](#citations-and-references)
- [Licensing and Dataset Terms](#licensing-and-dataset-terms)
- [Author](#author)

---

## Papers Covered

### 1. PLBR — Pseudo-Labeling Bias Rectification ([`Paper_1_PLBR/`](Paper_1_PLBR/README.md))
- **Paper:** P. Guo, Y. Song, B. Wang, J. Liu, and Q. Zhang, *"PLBR: A Semi-Supervised Document Key Information Extraction via Pseudo-Labeling Bias Rectification,"* *IEEE Transactions on Knowledge and Data Engineering (TKDE)*, vol. 36, no. 12, pp. 9025–9036, 2024. ([doi:10.1109/TKDE.2024.3443928](https://doi.org/10.1109/TKDE.2024.3443928))
- **Problem:** Closed-set semi-supervised DKIE where only **5%** or **10%** of training *documents* are labelled, and all 7 BIO classes appear in the labelled set.
- **Core idea:** An EMA teacher–student framework with two modules:
  - **SMBR** (Similarity Matrix Bias Rectification) to refine context-dependent pseudo-labels using labelled–pseudo and labelled–unlabelled similarity matrices.
  - **DBAA** (Dual Branch Adaptive Alignment) adding intra-class (class-queue cosine) and inter-class (row-weighted contrastive) alignment losses.
- **Artifacts:** [`PLBR_FUNSD_Implementation.ipynb`](Paper_1_PLBR/notebooks/PLBR_FUNSD_Implementation.ipynb), [`PLBR_Implementation_Report.pdf`](Paper_1_PLBR/paper/PLBR_Implementation_Report.pdf), [`results_summary.csv`](Paper_1_PLBR/results/results_summary.csv), and 12 experiment JSONs.

### 2. CMSS-SRE — Synergistic Refinement Estimation ([`Paper_2_CMSS_SRE/`](Paper_2_CMSS_SRE/README.md))
- **Paper:** P. Guo, Y. Song, B. Wang, Y. Cao, J. Ren, C. Ji, J. Liu, Q. Zhang, and Q. Mao, *"Class-Missing Semi-supervised document key information extraction via synergistic refinement estimation,"* *Information Processing and Management*, vol. 63, article 104335, 2026. ([doi:10.1016/j.ipm.2025.104335](https://doi.org/10.1016/j.ipm.2025.104335))
- **Problem:** Class-Missing Semi-Supervised (CMSS) DKIE where **5% of words per known class** (`O`, `QUESTION`, `ANSWER`) are labelled, and **no `HEADER` word is ever labelled**. The model must still predict all 7 BIO classes.
- **Core idea:** Two components trained on top of LayoutLMv3:
  - **PPE** (Progressive Prototype Estimation) to detect unknown-class words and reduce bias toward majority known classes. *(Main run replaces the literal Eq. 2 distance score with a block-level label-density GMM; literal Eq. 2 is kept as `sre_eq2`.)*
  - **SR** (Synergistic Refinement) combining consensus k-NN, Dynamic Threshold Hash (DTHR), and Structural Calibration (LCC) for multi-granularity graph contrastive learning.
- **Artifacts:** [`sre-funsd.ipynb`](Paper_2_CMSS_SRE/notebooks/sre-funsd.ipynb), modular package [`src/srekit/`](Paper_2_CMSS_SRE/src/srekit/), [`SRE on FUNSD implementation report.pdf`](Paper_2_CMSS_SRE/paper/SRE%20on%20FUNSD%20implementation%20report.pdf), [`RESULTS.md`](Paper_2_CMSS_SRE/results/experiments/RESULTS.md), and 29 run JSONs (+ 5 split JSONs).

---

## Side-by-Side Comparison

| Aspect | Paper 1: PLBR (`Paper_1_PLBR/`) | Paper 2: CMSS-SRE (`Paper_2_CMSS_SRE/`) |
|---|---|---|
| **Venue / Year** | IEEE TKDE 2024 | Information Processing & Management 2026 |
| **SSL Setting** | Closed-set (all classes seen) | Class-missing (`HEADER` completely unlabelled) |
| **Labelled Data Budget** | 5% (7 docs) / 10% (15 docs) | 5% of *words* per known class, 0% of `HEADER` |
| **Backbone** | `jinho8345/bros-base-uncased` (pinned) | `microsoft/layoutlmv3-base` (pinned) |
| **Input Modalities** | Text + 2D bounding boxes | Text + 2D bounding boxes + page image |
| **Core Modules** | EMA Teacher–Student, SMBR, DBAA | PPE, SR (k-NN + DTHR + SC), Graph InfoNCE |
| **Augmentations** | Weak: SR (~10%), Strong: RI (~10%) | Weak: SR (5%), Strong: RI (10%) |
| **Data Source** | Official FUNSD files (`dataset/funsd/`) | Hugging Face `nielsr/funsd-layoutlmv3` (pinned) |
| **Validation / Selection** | None (fixed evaluation at epoch 80) | 20 held-out dev pages (known-class F1) |
| **Training Setup** | 80 epochs, batch 8 (`micro_batch=2`), Adam | 80 epochs, batch 8, AdamW, T4 x2 resumable |
| **Seeds Evaluated** | 1 (seed 1) | Up to 5 (seeds 0–4; partial ablations) |
| **Code Format** | Single Jupyter notebook | Jupyter notebook + [`src/srekit/`](Paper_2_CMSS_SRE/src/srekit/) package |
| **Automated Verification** | Memory probe + post-run audit cell | Equation, split, alignment, overfit & leakage gates |

> [!NOTE]
> The F1 numbers of Paper 1 and Paper 2 are **not directly comparable** with each other: they use different backbones, modalities, labelling units (documents vs. words), class visibility (closed-set vs. class-missing), model-selection protocols, and seed counts.

---

## Shared Dataset: FUNSD

Both implementations evaluate on **[FUNSD](https://guillaumejaume.github.io/FUNSD/)** (Jaume et al., 2019), a benchmark of noisy scanned English forms with **149 training pages** and **50 test pages** across 4 entity types encoded as 7 BIO tags (`O`, `B/I-HEADER`, `B/I-QUESTION`, `B/I-ANSWER`):

- **Paper 1 (PLBR)** uses the 149 / 50 official split directly, selecting 5% (7 docs) or 10% (15 docs) as labelled. After cleaning empty-text words: 21,888 train / 8,707 test words.
- **Paper 2 (CMSS-SRE)** loads `nielsr/funsd-layoutlmv3` (30,595 total words), holds out **20 dev pages** from the 149 training pages (129 train / 20 dev / 50 test), and samples 5% of words per known class while masking 100% of `B-HEADER` and `I-HEADER`.

---

## Repository Structure

```text
Uttam_Intern_Dec26/
├── README.md                                  # This unified overview
├── .gitignore
├── Paper_1_PLBR/
│   ├── README.md                              # Detailed PLBR documentation
│   ├── requirements.txt
│   ├── dataset/funsd/                         # 149 train + 50 test annotations & images
│   ├── docs/
│   │   ├── paper_fig2_framework.png
│   │   └── plbr_architecture.svg
│   ├── notebooks/
│   │   └── PLBR_FUNSD_Implementation.ipynb    # Full PLBR training & evaluation notebook
│   ├── paper/
│   │   └── PLBR_Implementation_Report.pdf
│   └── results/
│       ├── experiments/                       # 12 run JSONs (bros_<ratio>pct_<run>_s1.json)
│       ├── figures/                           # Training curves & confusion matrix
│       ├── splits/                            # split_5pct_seed1.json, split_10pct_seed1.json
│       └── results_summary.csv
└── Paper_2_CMSS_SRE/
    ├── README.md                              # Detailed CMSS-SRE documentation
    ├── requirements.txt                       # Pinned environment of the saved run
    ├── notebooks/
    │   └── sre-funsd.ipynb                    # Full SRE notebook with saved outputs
    ├── paper/
    │   ├── SRE on FUNSD implementation report.pdf
    │   └── download.txt
    ├── src/srekit/                            # Reusable modules matching notebook %%writefile cells
    │   ├── config.py, data.py, model.py, metrics.py
    │   ├── ppe.py, graph.py, train.py
    │   └── checks.py, experiments.py, demo.py
    └── results/
        ├── experiments/                       # 29 run JSONs, 5 split JSONs, RESULTS.md, plots
        ├── figures/                           # Paper fig, curves, confusion matrices, demo pages
        ├── splits/                            # split_s0.json
        └── __results___files/                 # Notebook-exported images
```

---

## Headline Results

All scores below are **entity-level F1 (`seqeval`)** on the 50 FUNSD test pages.

### Paper 1 — PLBR (BROS, single seed, `micro_batch=2`)

| Run | 5% F1 | 10% F1 | 10% Paper (5-run mean) |
|---|---:|---:|---:|
| `base` (no SMBR, no DBAA) | 54.81 | 67.86 | 62.18 |
| `smbr` | 55.51 | 67.12 | 69.61 |
| `intra` | 55.59 | 67.31 | — |
| `inter` | 55.27 | 68.09 | — |
| `dbaa` (`intra` + `inter`) | 56.31 | **68.90** | — |
| `full` (SMBR + DBAA) | **57.74** | 68.14 | 71.47 |

*Paper's 5% `full` F1: 64.24 ± 0.38. Paper's 100% fully supervised F1: 83.05 ± 0.26 (not run in this repo). Full precision, recall, class-wise F1, and word/pseudo-label accuracy tables are in [`Paper_1_PLBR/README.md`](Paper_1_PLBR/README.md#experiments-and-results).*

### Paper 2 — CMSS-SRE (LayoutLMv3, 5 seeds, dev-selected checkpoint)

| Run | Seeds | Known F1 | Unknown (`HEADER`) F1 | All F1 | Paper (Known / Unknown / All) |
|---|:-:|---:|---:|---:|---|
| `B0` (Fully supervised) | 5 | 91.64 ± 0.52 | 65.95 ± 1.54 | 90.14 ± 0.48 | 93.03 / 63.88 / 90.71 |
| `B1` (5% supervised only) | 5 | 85.53 ± 0.32 | 0.00 ± 0.00 | **83.01 ± 0.30** | not reported |
| `B2` (SimMatch + OOD + K-means) | 5 | 76.92 ± 3.78 | 6.58 ± 2.59 | 64.70 ± 8.33 | 43.78 / 24.32 / 42.63 |
| **`sre` (Full SRE)** | 5 | 82.80 ± 1.66 | **23.34 ± 6.19** | 74.55 ± 3.71 | 62.14 / 40.34 / 60.82 |

*Partial ablations (`ppe`, `knn`, `dthr`, `knn_sc`, `sc`, `sre_eq2`, `sre_no_r`), last-epoch results, and secondary token-level macro F1 are in [`Paper_2_CMSS_SRE/results/experiments/RESULTS.md`](Paper_2_CMSS_SRE/results/experiments/RESULTS.md) and [`Paper_2_CMSS_SRE/README.md`](Paper_2_CMSS_SRE/README.md#experimental-results).*

---

## Quick Start

Both sub-projects are designed to run on a **CUDA GPU** (recommended: Kaggle). Each uses its own environment and requirements file.

```bash
git clone https://github.com/tejas25csz0008/Uttam_Intern_Dec26.git
cd Uttam_Intern_Dec26
```

### Run Paper 1 (PLBR)
```bash
cd Paper_1_PLBR
python -m venv .venv && source .venv/bin/activate
pip install torch -r requirements.txt jupyter
jupyter notebook notebooks/PLBR_FUNSD_Implementation.ipynb
```
- **Kaggle:** Upload `Paper_1_PLBR/notebooks/PLBR_FUNSD_Implementation.ipynb`, enable GPU + Internet, and run all cells.
- **Local data note:** To use the bundled `Paper_1_PLBR/dataset/funsd/` directory instead of downloading, set `DATA_ROOT = "../dataset/funsd"` in the notebook's data-loading cell.

### Run Paper 2 (CMSS-SRE)
```bash
cd Paper_2_CMSS_SRE
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
export PYTHONPATH=src

# Verify equations, seqeval agreement, and header-blind selection
python -c "from srekit import checks; checks.check_maths()"

# Rebuild the summary table from committed JSONs
python -c "from srekit import experiments as ex; print(ex.results_table(ex.load_results('results/experiments')))"

# Run a single experiment (requires GPU)
python -m srekit.experiments --run sre --seed 0 --out sre_results
```
- **Kaggle:** Upload `Paper_2_CMSS_SRE/notebooks/sre-funsd.ipynb`, set **Accelerator = GPU T4 x2** and **Internet = On**, test with `RUN_MODE = "smoke"`, then run `RUN_MODE = "full"`.
- Trained checkpoints (`*.pt`) are excluded from git in both sub-projects.

---

## Visual Highlights

### Paper 1 — PLBR Architecture & 10% Training Curves
| Implemented Architecture | Training Losses (10% Labelled) |
|---|---|
| ![PLBR architecture](Paper_1_PLBR/docs/plbr_architecture.svg) | ![PLBR 10% training curves](Paper_1_PLBR/results/figures/__results___38_0.png) |

## Qualitative Results (FUNSD, 10% Labeled Data)

Side-by-side comparison of **Ground Truth** vs. **PLBR-BROS (EMA Teacher)** predictions on the FUNSD test set.  
Color legend: **HEADER** (orange), **QUESTION** (blue), **ANSWER** (green), **OTHER** (gray), **Misclassified** (red border).

### Sample — Purchase Requisition (`87147607`, 16/204 words misclassified, ~92.2% word accuracy)
![Sample 40 Prediction](Paper_1_PLBR/results/working_fig/bros_10pct_full_s2_demo_sample40.png)


### Paper 2 — CMSS-SRE Curves & Qualitative Prediction
| Full SRE Curves (Seed 0) | Test Page 26 (GT vs. Prediction, 100% word acc.) |
|---|---|
| ![SRE curves](Paper_2_CMSS_SRE/results/figures/curves_sre.png) | ![SRE test page 26](Paper_2_CMSS_SRE/results/figures/test_page_26.png) |

---

## Key Deviations and Caveats

- **Paper 1 (PLBR):**
  - Trains with `micro_batch = 2` and gradient accumulation across the 8-document batch, which alters SMBR similarity matrices, DBAA ranking/contrastive pools, and queue update frequency compared to a true batch of 8.
  - Documents 10 explicit deviations (D1–D10), notably applying SMBR Eq. 6 to soft teacher probabilities (D1), clamping Gamma samples to `[0, 1]` (D2), and using normalised descending ranks in DBAA (D3).
  - Single seed only (seed 1); no variance estimate.
- **Paper 2 (CMSS-SRE):**
  - Main `sre` runs replace Eq. 2's prototype-distance unknown detector with a layer-8 block-level label-density score + 2-component GMM, plus a box-start rule to separate `B-HEADER` / `I-HEADER`.
  - Model selection uses known-class gold labels on 20 held-out dev pages (extra label information beyond the 5% training budget).
  - Several ablation runs stopped at Kaggle's 11-hour session limit; many ablation rows are 1–2 seeds.
  - Note: `Paper_2_CMSS_SRE/README.md` uses `srekit`'s `results/` JSONs as ground truth; see the full deviations table there.

---

## Citations and References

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

@article{guo2026sre,
  author  = {Guo, Pengcheng and Song, Yonghong and Wang, Boyu and Cao, Yankai and Ren, Jiayang and Ji, Chaojie and Liu, Jiahao and Zhang, Qi and Mao, Qiangqiang},
  title   = {Class-Missing Semi-supervised document key information extraction via synergistic refinement estimation},
  journal = {Information Processing and Management},
  volume  = {63},
  pages   = {104335},
  year    = {2026},
  doi     = {10.1016/j.ipm.2025.104335}
}
```

Key foundational references: [BROS (Hong et al., AAAI 2022)](https://arxiv.org/abs/2108.04539), [LayoutLMv3 (Huang et al., ACM MM 2022)](https://arxiv.org/abs/2204.08387), [FUNSD (Jaume et al., ICDARW 2019)](https://guillaumejaume.github.io/FUNSD/), [Mean Teacher (Tarvainen & Valpola, NeurIPS 2017)](https://arxiv.org/abs/1703.01780), [SimMatch (Zheng et al., CVPR 2022)](https://arxiv.org/abs/2203.06915), and [EDA (Wei & Zou, EMNLP 2019)](https://arxiv.org/abs/1901.11196).

---

## Licensing and Dataset Terms

- **FUNSD:** Distributed for non-commercial, research, and educational use under the [FUNSD terms of use](https://guillaumejaume.github.io/FUNSD/work/). Images originate from RVL-CDIP and remain subject to copyright. Note that `Paper_1_PLBR/dataset/funsd/` is currently tracked in this repository (contrary to the note in `Paper_1_PLBR/README.md`); verify redistribution rights before sharing or publishing copies.
- **Model weights:** Check the respective Hugging Face model cards for [`jinho8345/bros-base-uncased`](https://huggingface.co/jinho8345/bros-base-uncased) and [`microsoft/layoutlmv3-base`](https://huggingface.co/microsoft/layoutlmv3-base).
- **Paper figures:** Original paper diagrams (e.g., `Paper_1_PLBR/docs/paper_fig2_framework.png`) remain copyright of their respective publishers.

---

## Implementation and Documentation

**Uttam Kumar Singh**
