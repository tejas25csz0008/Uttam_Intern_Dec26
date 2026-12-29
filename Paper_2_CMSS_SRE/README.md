# Class-Missing Semi-supervised Document Key Information Extraction (SRE) on FUNSD

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.20.2-FFD21E)
![Backbone](https://img.shields.io/badge/Backbone-LayoutLMv3--base-6f42c1)
![Dataset](https://img.shields.io/badge/Dataset-FUNSD-2ea44f)
![Type](https://img.shields.io/badge/Type-Independent%20reimplementation-lightgrey)

An independent implementation, for FUNSD only, of the method in Guo et al., *Class-Missing Semi-supervised document key information extraction via synergistic refinement estimation*, Information Processing and Management 63 (2026) 104335. The full run is in [`notebooks/sre-funsd.ipynb`](notebooks/sre-funsd.ipynb), the same modules are in [`src/srekit/`](src/srekit/), and the saved results are in [`results/`](results/).

**The setting:** only 5 % of the words of each known class are labeled, and **no HEADER word is ever labeled**. The model still has to find headers.

> [!IMPORTANT]
> **Headline finding.** Full SRE finds the unknown HEADER class (entity F1 **23.34 ± 6.19**, against **0.00** for supervised-only training), but its overall F1 (**74.55 ± 3.71**) is **lower** than the supervised-only baseline (**83.01 ± 0.30**). The paper's numbers are not reproduced. See [Experimental results](#experimental-results).

---

## Table of contents

1. [Abstract and motivation](#abstract-and-motivation)
2. [Problem statement and objectives](#problem-statement-and-objectives)
3. [Contributions](#contributions)
4. [Original research paper](#original-research-paper)
5. [Background](#background)
6. [Original paper architecture](#original-paper-architecture)
7. [Implemented architecture](#implemented-architecture)
8. [Architecture comparison](#architecture-comparison)
9. [Mathematical formulation and algorithms](#mathematical-formulation-and-algorithms)
10. [SRE components in detail](#sre-components-in-detail)
11. [Dataset](#dataset)
12. [Preprocessing and token alignment](#preprocessing-and-token-alignment)
13. [Labeled and unlabeled data strategy](#labeled-and-unlabeled-data-strategy)
14. [Repository structure](#repository-structure)
15. [Technology stack](#technology-stack)
16. [Installation](#installation)
17. [Dataset download and preparation](#dataset-download-and-preparation)
18. [Training pipeline and hyperparameters](#training-pipeline-and-hyperparameters)
19. [Evaluation methodology](#evaluation-methodology)
20. [Experimental results](#experimental-results)
21. [Ablation study](#ablation-study)
22. [Demo: Document Key Information Extraction](#demo-document-key-information-extraction)
23. [Prediction and inference](#prediction-and-inference)
24. [Reproducibility](#reproducibility)
25. [Deviations and limitations](#deviations-and-limitations)
26. [Troubleshooting](#troubleshooting)
27. [References and acknowledgements](#references-and-acknowledgements)

---

## Abstract and motivation

Document key information extraction (DKIE) turns a scanned form into structured fields. Annotating documents word by word is expensive, so semi-supervised learning uses a few labels plus many unlabeled words. Ordinary semi-supervised methods assume that every class in the unlabeled data also has labeled examples. Real documents break that assumption: rare field types may never be annotated.

The paper calls this **Class-Missing Semi-supervised (CMSS) DKIE** and proposes **Synergistic Refinement Estimation (SRE)**, with two parts:

- **Progressive Prototype Estimation (PPE)** estimates which unlabeled words belong to unknown classes and reduces the bias toward majority known classes.
- **Synergistic Refinement (SR)** cleans up a neighbour graph between words and uses it for contrastive learning.

This repository implements both on FUNSD with a LayoutLMv3 backbone, adds leakage and maths checks, and reports what was actually measured.

## Problem statement and objectives

Let the labeled set be $D_l=\{(x_i^l,y_i^l)\}$ and the unlabeled set $D_u=\{x_i^u\}$. Labels seen in $D_l$ form the known classes $C_K$, a strict subset of all classes. The rest are unknown classes $C_U$. The model must classify words into **all** classes.

| Group | BIO classes on FUNSD |
|---|---|
| Known (5) | `O`, `B-QUESTION`, `I-QUESTION`, `B-ANSWER`, `I-ANSWER` |
| Unknown (2) | `B-HEADER`, `I-HEADER` |

**Objectives**

1. Implement PPE (Eqs. 1–7) and SR (Eqs. 8–16) on top of LayoutLMv3.
2. Guarantee that hidden labels never influence training.
3. Compare against supervised-only, SimMatch-style and fully supervised references.
4. Measure the contribution of each component.

## Contributions

The **method** is the paper authors' work. This implementation adds:

- A self-contained, resumable pipeline that splits runs across two GPUs, one process per GPU.
- Explicit, documented decisions where the paper is ambiguous or cannot be applied as printed.
- A block-level "label density" rule for finding unknown-class words, with the literal Eq. 2 reading kept as a comparison run.
- Automated gates: equation unit checks, split checks, token alignment checks, a 5-page overfit test and a hidden-label scrambling test.
- Separate entity-level and token-level reporting over up to five seeds.

## Original research paper

| Field | Value |
|---|---|
| Title | Class-Missing Semi-supervised document key information extraction via synergistic refinement estimation |
| Authors | Pengcheng Guo, Yonghong Song, Boyu Wang, Yankai Cao, Jiayang Ren, Chaojie Ji, Jiahao Liu, Qi Zhang, Qiangqiang Mao |
| Venue | Information Processing and Management, vol. 63 (2026), article 104335 |
| DOI | [10.1016/j.ipm.2025.104335](https://doi.org/10.1016/j.ipm.2025.104335) |
| Code link printed in the paper | `https://github.com/anonymoulink/SRE_DKIE` (not used or verified here) |
| Datasets in the paper | CORD, FUNSD, EPHOIE, plus ImageNet100 and CUB |

## Background

| Concept | Role here |
|---|---|
| **LayoutLMv3** | Document encoder that combines text, word boxes and the page image |
| **BIO tagging** | `B-` opens an entity, `I-` continues it, `O` is outside any entity |
| **Pseudo-labeling** | The model's own predictions act as targets for unlabeled words |
| **Consistency regularisation** | Targets come from a weakly augmented view and train a strongly augmented view |
| **Prototype** | One representative vector per class |
| **Gaussian mixture model (GMM)** | Soft clustering, used to separate two score populations |
| **Graph contrastive learning** | Words linked in a graph are pulled together, others pushed apart |

---

## Original paper architecture

Reconstructed from the paper's Fig. 2, Section 3 and Algorithm 1.

```mermaid
flowchart TB
    subgraph L["Labeled data D_l (known classes)"]
        XL["x^l"] --> FL["Extractor F (LayoutLMv3)"]
        FL --> CL["Cls head Φ_cls"]
        CL --> PB["p̄"]
        PB --> LS["Supervised loss L_sup"]
    end
    subgraph U["Unlabeled data D_u (known and unknown classes)"]
        XU["x^u"] --> AUG["Augmentations A_w, A_s"]
        AUG --> FU["Extractor F (shared)"]
        FU --> PR["Proj head Φ_pro"]
        FU --> CU["Cls head Φ_cls"]
        PR --> Z["z^w, z^s"]
        CU --> PD["Prediction distribution p′"]
    end
    subgraph PPE["Progressive Prototype Estimation"]
        ADP["Adaptive Debiased Prototype q_k"] --> PDM["Prototype Distance Measurement"]
        PDM --> GMM["GMM with |C_U| components"]
    end
    FL --> ADP
    Z --> PDM
    GMM --> W["Weight: adaptive factor w, coefficient r_i"]
    subgraph SR["Synergistic Refinement"]
        G1["Consensus k-NN graph"] --> G2["Dynamic Threshold Hash"]
        G2 --> G3["Structural Calibration (LCC)"]
    end
    Z --> G1
    PD --> G1
    G3 --> LM["Multi-granularity loss L_mul"]
    PD --> LU["Unsupervised loss L_un"]
    W --> LU
    LS --> T["L_total = L_sup + L_un + β·L_mul"]
    LU --> T
    LM --> T
```

*Fig. 2 of the paper labels the prototype block "ARP"; its caption and text call it Adaptive Debiased Prototype (ADP).*

## Implemented architecture

Reconstructed from the code. Class and function names are the ones in `srekit/`.

### Model (`SREModel`, `srekit/model.py`)

```mermaid
flowchart TB
    IN["input_ids, bbox, attention_mask, pixel_values"] --> BB["LayoutLMv3Model backbone"]
    BB --> GT["Gather first sub-word of each word<br/>h: 768-d"]
    GT --> DR["Dropout 0.1"]
    DR --> PJ["proj: Linear 768→768, ReLU, Linear 768→128<br/>z: 128-d"]
    PJ --> CF["classifier: Linear 128→7"]
    CF --> OUT["logits over 7 BIO classes"]
    PJ -. training only .-> PR["proj_rep: MLP 128→128→128<br/>(representation graph loss)"]
    CF -. softmax × prototype similarity, training only .-> PC["proj_cls: MLP 7→128→128<br/>(class graph loss)"]
    BB -. encoder layer 8 hook, no-grad passes .-> MID["mid features for label_density_score"]
```

The classifier reads the projected embedding `z`, following line 4 of the paper's Algorithm 1. Every prediction therefore passes through the 128-d projection.

### SRE training logic

```mermaid
flowchart TB
    subgraph E["Once per epoch from epoch 16: Trainer.estimate → estimate_sre"]
        WV["Weak view of all training pages"] --> Q["eq1_prototypes<br/>known-class prototypes"]
        WV --> LD["label_density_score<br/>layer-8 features pooled per layout block"]
        LD --> GM["_gmm2: 2-component GMM<br/>computed once, then frozen"]
        GM --> UNK["unk: posterior > 0.9<br/>undecided: 0.5 to 0.9"]
        UNK --> BI["B/I-HEADER by run_starts<br/>(new box → B)"]
        Q --> PT["7 prototypes"]
        BI --> PT
    end
    subgraph S["Every batch: Trainer.losses"]
        O["original view"] --> SUP["cross-entropy on labeled words"]
        WK["weak view (no grad)"] --> PS["pseudo-labels"]
        ST["strong view"] --> UL["unsup_loss: Eqs. 3–7"]
        PS --> UL
        WK --> SRL["sr_loss: eq8_knn → eq9_11_dthr → eq12_13_sc → graph_nce"]
        ST --> SRL
    end
    UNK --> PS
    BI --> PS
    PT --> SRL
    SUP --> TOT["L = L_sup + L_un + 0.2·L_mul"]
    UL --> TOT
    SRL --> TOT
```

## Architecture comparison

```mermaid
flowchart LR
    subgraph P["Paper"]
        P1["LayoutLMv3"] --> P2["Prototypes"] --> P3["Distances to prototypes"] --> P4["GMM, |C_U| components"] --> P5["SR graph"]
    end
    subgraph I["This implementation (preset sre)"]
        I1["LayoutLMv3"] --> I2["Prototypes<br/>(used for class embeddings)"]
        I1 --> I3["Label density score on layout blocks"] --> I4["GMM, 2 components: unknown or not"] --> I5["Box-based B/I naming"] --> I6["SR graph"]
        I2 --> I6
    end
    P3 -. "replaced" .-> I3
```

| Component | Original paper | Implementation | Status |
|---|---|---|---|
| Feature extractor | LayoutLMv3 | `microsoft/layoutlmv3-base`, pinned revision, first sub-word per word | ✅ Implemented |
| Classification head | Φ_cls; the method text feeds it extractor features, Algorithm 1 feeds it projected features | `Linear(128→7)` on `z` | ✅ Implemented (Algorithm 1 reading) |
| Projection heads | MLP Φ_pro, plus another head for the graph loss | `proj`, `proj_rep`, `proj_cls`; sizes chosen here | ✅ Implemented |
| Prototype estimation | ADP, Eq. 1 | Cosine-weighted, per batch, then count-weighted average; weights clamped at 1e-6 | 🔶 Modified |
| Unknown-class detection | Euclidean distance to prototypes, then GMM (Eq. 2) | Label density on layer-8 block features, then 2-component GMM. Eq. 2 reading available as `sre_eq2` | 🔶 **Replaced in the main run** |
| B- vs I- for unknown words | Not specified | Layout rule: first word of a box is `B-HEADER` | ➕ Added |
| Refinement mechanism | k-NN, DTHR, LCC | Same three stages; DTHR and LCC filter the k-NN edges | ✅ Implemented (details differ) |
| Training objectives | L_sup + L_un + β·L_mul | Same sum; several terms adjusted (see below) | 🔶 Modified |
| Optimiser | Adam | AdamW | 🔶 Modified |
| Model selection | Not described | 20 held-out pages, known-class F1 | ➕ Added |
| Inference | Trained F, Φ_cls, Φ_pro are returned; no separate inference procedure | `argmax` of classifier logits; no PPE or graph | ✅ Consistent |
| CORD, EPHOIE, generic datasets | Evaluated | Not run | ❌ Missing |
| Most comparison baselines | About twenty methods | Only supervised references and a simplified SimMatch + OOD + K-means | ❌ Missing |

---

## Mathematical formulation and algorithms

Equation numbers follow the paper. "Code" notes state what is actually computed.

### Prototypes (Eq. 1)

```math
q_k=\frac{\sum_j w_{k,j}\,z_{k,j}}{\sum_j w_{k,j}},\qquad w_{k,j}=\cos(z_{k,j},\,z_k)
```

$z_{k,j}$ are the labeled features of class $k$ in batch $j$, and $z_k$ is the class's global representation. **Code:** $z_k$ is the mean of all labeled words of the class.

### Unknown-class mixture (Eq. 2)

```math
d_i=\mathrm{Dist}(z_i^u,q_k),\qquad p(d)=\sum_{i=1}^{|C_U|}\phi_i\,\mathcal N(d_i\mid\mu_i,\Sigma_i)
```

**Code:** the main run does not use $d_i$ for this decision (see [PPE](#progressive-prototype-estimation)).

### Adaptive threshold (Eq. 3)

```math
U=\frac{\overline{\hat p}_{\text{known}}}{\log\left(\overline{\hat p}_{\text{unknown}}\right)+\nu}
```

As printed, $U$ is negative because the logarithm of a probability is negative. **Code:** uses $|\log(\cdot)|$, and the unknown-class threshold is $\mathrm{clip}(\tau-U,\,0,\,\tau)$.

### Adaptive factor and reliability (Eqs. 4–7)

```math
w=\log P(X_{\text{filter}}),\qquad r_i=\frac{1}{\nu+T\,(1-p_i+R)}
```

```math
\mathcal L_{un}=\sum_i r_i\,\mathbb 1(\hat p_i\ge\tau_i)\,H\big(\hat y_i,\;p(\mathcal A_s(x_i^u))+w\big)
```

**Code:** $w$ is the log of the normalised mean strong-view prediction over accepted words, added to the logits. The loss is the **mean** over accepted words, not the sum.

With $T=2$ and $R=0.4$, $r_i$ rises from about 0.36 at $p_i=0$ to 1.25 at $p_i=1$. So the printed formula gives *less* weight to low-probability words, which runs against the paper's stated aim of attending more to minority-class samples.

### Graph construction and refinement (Eqs. 8–13)

```math
g_a(i,j)=\begin{cases}z_i^\top z_j & i\ne j,\ z_i\in NN_k(z_j)\\0&\text{otherwise}\end{cases}
\qquad
\xi=\hat K\cdot\frac{\arccos(\bar s)}{\pi}
```

```math
H=\mathbb 1\left[zz^\top>0\right],\qquad G_b(i,j)=\mathbb 1\left[d_{\text{Hamming}}(h_i,h_j)\le\xi\right]
```

Structural calibration keeps, for each pseudo-class, the largest connected component (LCC) and treats same-class pairs inside it as positives. **Code:** $\hat K$ is the number of words in the graph, $\bar s$ is the mean over distinct row pairs, and the k-NN graph is binary and symmetrised.

### Contrastive and total loss (Eqs. 14–18)

```math
z^{ws}=\alpha z^s+(1-\alpha)z^w,\qquad z^{sw}=\alpha z^w+(1-\alpha)z^s
```

```math
\mathcal L_{mul}=\gamma\,\mathcal L^{con}_{cls}+(1-\gamma)\,\mathcal L^{con}_{p},\qquad
\mathcal L_{total}=\mathcal L_{sup}+\mathcal L_{un}+\beta\,\mathcal L_{mul}
```

**Code:** `graph_nce` is InfoNCE with the minus sign, temperature 0.07, symmetrised. The positives of a word are its other view plus its graph neighbours.

### Training algorithm (as implemented)

```text
for epoch in 1..80:
    if epoch > 15:
        compute known-class prototypes on the weak view of all training pages
        if first SSL epoch: score unlabeled words and fit the GMM (kept afterwards)
    for each batch of 8 pages:
        L = cross-entropy(original view, labeled words)
        if epoch > 15:
            pseudo-label = box-based HEADER name   if unknown (GMM or weak argmax)
                           skipped                 if undecided
                           weak argmax over known  otherwise
            L += unsup_loss(strong view)
            L += 0.2 * sr_loss(weak, strong)
        optimiser step
    every 5 epochs: score dev pages; keep the best checkpoint from epoch 30 on
```

## SRE components in detail

### Progressive Prototype Estimation

| Step | Implementation (`srekit/ppe.py`) |
|---|---|
| Prototypes | `eq1_prototypes`, one per known class |
| Unknown score | `label_density_score`: average layer-8 features over words that share a box, standardise, keep up to 100 principal components, fit a page-cross-fitted logistic regression of "block has a labeled word" against "block has none" |
| Split | `_gmm2`: words with posterior above 0.9 become unknown; 0.5 to 0.9 are left out of the loss |
| Naming | `run_starts`: a word that opens a new box is `B-HEADER`, others `I-HEADER` |
| Unknown prototypes | Mean embedding of the unknown members, separately for B and I |

**Why the distance rule was replaced.** The idea behind the density rule is that 5 % of every known class is labeled and 0 % of the unknown classes, so feature regions without any labeled words are suspicious. On seed 0 it gave HEADER F1 of 33.90, against 10.22 for the literal Eq. 2 run (`sre_eq2`). This is one seed only.

> The rule relies on FUNSD words sharing segment boxes and on every known class being sampled at the same rate. Neither may hold on other data.

### Synergistic Refinement

| Stage | Function | What it does |
|---|---|---|
| Consensus graph | `eq8_knn` (k = 5) | Links each word to its nearest neighbours by cosine similarity |
| Dynamic Threshold Hash | `eq9_11_dthr` | Removes edges whose hash rows differ by more than ξ |
| Structural Calibration | `eq12_13_sc` | Keeps the largest component of each pseudo-class |
| Representation level | `sr_loss` with `proj_rep` | Contrastive loss on mixed views |
| Class level | `sr_loss` with `proj_cls` | Same on classifier probability × prototype similarity |

The graphs are built over words that have a pseudo-label in the current batch.

---

## Dataset

**FUNSD** (Jaume et al., 2019) is a set of noisy scanned English forms: 199 pages, 149 for training and 50 for testing. The paper reports 9,707 entities. This project uses the Hugging Face version [`nielsr/funsd-layoutlmv3`](https://huggingface.co/datasets/nielsr/funsd-layoutlmv3) at revision `ccd2a77745b0dc9f154a91db1219ec05c86ce7ec`.

| Statistic | Value |
|---|---|
| Pages: train / dev / test | 129 / 20 / 50 |
| Words, official train + test | 30,595 |
| Pages needing several 512-token windows | 5 |
| Labels | 7 BIO classes |

**Seed 0, the 129 training pages**

| Class | Words | Labeled | Share labeled |
|---|---:|---:|---:|
| O | 3,154 | 158 | 5.01 % |
| B-HEADER | 384 | 0 | 0.00 % |
| I-HEADER | 886 | 0 | 0.00 % |
| B-QUESTION | 2,828 | 141 | 4.99 % |
| I-QUESTION | 3,330 | 166 | 4.98 % |
| B-ANSWER | 2,405 | 120 | 4.99 % |
| I-ANSWER | 5,838 | 292 | 5.00 % |

Counts vary slightly by seed because the dev pages change.

## Preprocessing and token alignment

```mermaid
flowchart TB
    A["load_dataset (pinned revision)"] --> B["load_docs: words, boxes (0–1000), tags, page image"]
    B --> C["LayoutLMv3 image processor → pixel_values"]
    B --> D["make_split: dev pages + 5 % labeled words per known class"]
    D --> E["visible_labels: gold for labeled words, -1 elsewhere"]
    B --> F{"View"}
    F --> F1["original"]
    F --> F2["weak: synonym replacement, 5 %"]
    F --> F3["strong: random insertion, 10 %"]
    F1 & F2 & F3 --> G["Encoder.windows: 512 tokens, 128 overlap"]
    G --> H["collate: batch tensors + (window, position) of each original word"]
```

- Every view carries a `key` per word: the original word index, or `-1` for an inserted word. Views are joined by key, never by position.
- An inserted word copies the box of the word before it.
- Each word is represented by its **first sub-word**. If a word appears in two windows, the one with more surrounding context is used.
- `check_alignment` verifies that no word is lost in any view, and that single-window pages give the same token ids and boxes as the official tokenizer.

## Labeled and unlabeled data strategy

- **Dev split:** 20 of the 149 training pages are held out.
- **Labeled words:** 5 % of each known class, drawn independently from the other 129 pages.
- **Unlabeled words:** all other words on those pages, including every HEADER word.
- **Isolation:** `visible_labels` is the only label array given to the losses. `check_no_leakage` scrambles all hidden training labels and all test labels and confirms that pseudo-labels, thresholds and losses do not change.

> Sampling is per **word**, spread across all pages. The paper does not state its sampling unit precisely.
>
> Model selection reads the **known-class gold labels of all 20 dev pages**. This is label information beyond the 5 % budget.

---

## Repository structure

```text
Paper_2_CMSS_SRE/
├── README.md
├── requirements.txt              # package versions of the saved run
├── notebooks/
│   └── sre-funsd.ipynb           # complete implementation and saved outputs
├── paper/                        # the paper and a download log
├── src/srekit/
│   ├── config.py                 # Config, PRESETS, seeding
│   ├── data.py                   # split, augmentation, windows, alignment
│   ├── model.py                  # SREModel
│   ├── metrics.py                # entity and token scores
│   ├── ppe.py                    # Eqs. 1–7
│   ├── graph.py                  # Eqs. 8–16
│   ├── train.py                  # Trainer, checkpoints, diagnostics
│   ├── checks.py                 # automated gates
│   ├── experiments.py            # command line, scheduler, tables, plots
│   └── demo.py                   # Predictor, drawing, Gradio app
└── results/
    ├── experiments/              # one JSON per finished run, splits, RESULTS.md, plots
    ├── figures/                  # curves, confusion matrices, example pages
    ├── splits/                   # seed 0 split
    └── __results___files/        # images exported from the notebook
```

The modules in `src/srekit/` match the `%%writefile` cells of the notebook.

## Technology stack

Versions recorded in the saved run:

| Package | Version | Package | Version |
|---|---|---|---|
| torch | 2.11.0 (CUDA 13.0 build) | numpy | 2.1.3 |
| transformers | 5.20.2 | scipy | 1.16.3 |
| datasets | 4.8.5 | scikit-learn | 1.6.1 |
| tokenizers | 0.23.3 | matplotlib | 3.10.0 |
| seqeval | 1.2.2 | pillow | 13.0.0 |
| nltk | 3.9.1 | | |

Hardware: two NVIDIA Tesla T4 GPUs (14.6 GB each) on Kaggle. The optional demo also needs `gradio`, `pytesseract` and the Tesseract binary.

## Installation

### Option A: Kaggle (the environment used)

1. Upload `notebooks/sre-funsd.ipynb`.
2. Set **Accelerator = GPU T4 x2** and **Internet = On**.
3. Set `RUN_MODE = "smoke"` and choose **Run all**. Smoke scores are meaningless; this only checks that the code runs.
4. Set `RUN_MODE = "full"`, then **Save Version → Save & Run All (Commit)**.
5. To continue after the time limit, attach the previous version's output with **Add Input**, then commit again. Finished runs are skipped and unfinished runs resume.

An optional Kaggle secret named `HF_TOKEN` speeds up downloads.

### Option B: local Linux machine

This path was not used for the reported results.

```bash
cd Paper_2_CMSS_SRE
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
export PYTHONPATH=src

python -c "from srekit import checks; checks.check_maths()"
```

`requirements.txt` pins the CUDA 13.0 build of PyTorch. For another CUDA version, edit the `torch` line. The commands below assume `PYTHONPATH=src` is still set.

Expected output of the last command: `PASS  Eqs. 1, 3-15, seqeval agreement and header-blind model selection`.

## Dataset download and preparation

No manual step is needed. The code downloads the dataset, the LayoutLMv3 weights (both at pinned revisions) and WordNet on first use.

```bash
python -c "
from srekit.config import make_config
from srekit import experiments as ex
processor, docs = ex.load_everything(make_config('sre', 0))
print(len(docs['train']), 'train pages;', len(docs['test']), 'test pages')
"
```

## Training pipeline and hyperparameters

```mermaid
flowchart TB
    A["Load data and run gates"] --> B["Epochs 1–15: supervised only, learning-rate warm-up"]
    B --> C["Epoch 16: first unknown-word estimate (frozen)"]
    C --> D["Epochs 16–80: supervised + unsupervised + graph losses, cosine decay"]
    D --> E["Every 5 epochs: dev known-class F1"]
    E --> F["Keep best checkpoint from epoch 30"]
    F --> G["Score test pages once with the best checkpoint (last epoch also recorded)"]
```

```bash
# one run
python -m srekit.experiments --run sre --seed 0 --out sre_results

# quick smoke test
python -m srekit.experiments --run sre --seed 0 --out smoke_results \
  --over '{"limit_docs":8,"epochs":2,"warmup_epochs":1,"batch_docs":4,"select_from":1,"eval_every":1}'
```

| Preset | Meaning |
|---|---|
| `B0` | Fully supervised upper bound |
| `B1` | 5 % supervised only |
| `B2` | SimMatch-style + OOD detection + K-means |
| `ppe`, `knn`, `dthr`, `knn_sc`, `sc` | Cumulative or partial ablations |
| `sre` | Full method |
| `sre_eq2` | Full method with the literal Eq. 2 rule |
| `sre_no_r` | Full method without the Eq. 6 reliability weight |

| Hyperparameter | Value | Hyperparameter | Value |
|---|---|---|---|
| Learning rate | 2e-5 | τ | 0.95 |
| Weight decay | 1e-2 (not on norms or 1-d parameters) | ν | 1e-5 |
| Batch | 8 pages | T, R | 2.0, 0.4 |
| Epochs | 80 | k (k-NN) | 5 |
| Warm-up | 15 epochs | α | 0.6 |
| Gradient clip | 1.0 | γ | 0.5 |
| Dropout | 0.1 | β | 0.2 |
| Max length / overlap | 512 / 128 | Contrastive temperature | 0.07 |
| Projection size | 128 | Unknown posterior cut-off | 0.9 |
| Mixed precision, gradient checkpointing | On | Feature layer for density rule | 8 |

![Learning-rate schedule](results/__results___files/__results___30_0.png)

In the timing pass, a supervised epoch took 16 s and an SRE epoch 46 s on one T4, or about 0.41 h and 1.04 h per 80-epoch run including a 15 % margin. The full plan was estimated at 50.8 GPU-hours. The saved session hit its 11-hour limit before finishing the ablations.

## Evaluation methodology

| Item | Definition |
|---|---|
| **Primary metric** | Entity-level precision, recall and F1 (`seqeval` entity extraction) on the 50 test pages |
| **Known** | QUESTION and ANSWER entities |
| **Unknown** | HEADER entities |
| **All** | All three types pooled |
| **Secondary metric** | Token-level macro F1 per BIO class; not comparable with entity F1 |
| **Model selection** | Dev known-class F1, with HEADER words removed first |
| **Spread** | Mean ± sample standard deviation over seeds 0–4 where available |

A Hungarian-matched score, which uses test labels to assign B/I among unknown outputs, is also stored as `entity_hungarian_EVAL_ONLY`. It is not reported here.

## Experimental results

Entity-level F1, dev-selected checkpoint:

| Run | Seeds | Known | Unknown | All | Paper (Known / Unknown / All) |
|---|:-:|---:|---:|---:|---|
| Fully supervised | 5 | 91.64 ± 0.52 | 65.95 ± 1.54 | 90.14 ± 0.48 | 93.03 / 63.88 / 90.71 |
| 5 % supervised only | 5 | 85.53 ± 0.32 | 0.00 ± 0.00 | **83.01 ± 0.30** | not reported |
| SimMatch + OOD + K-means | 5 | 76.92 ± 3.78 | 6.58 ± 2.59 | 64.70 ± 8.33 | 43.78 / 24.32 / 42.63 |
| **Full SRE** | 5 | 82.80 ± 1.66 | **23.34 ± 6.19** | 74.55 ± 3.71 | 62.14 / 40.34 / 60.82 |

**Reading the results**

- SRE finds headers where supervised-only training cannot.
- It pays for this on known classes (82.80 against 85.53) and on overall F1.
- HEADER F1 varies a lot between seeds: 33.90, 19.28, 18.52, 23.15, 21.85.
- SRE beats the SimMatch-style baseline on all three columns.
- Unknown F1 is well below the paper's 40.34.
- The paper comparison is **not like-for-like**. The dev split, sampling procedure, unknown-detection rule and baseline code differ. For example, the paper's SimMatch row is far lower on Known and All than the baseline measured here, and the cause has not been established.

<details>
<summary><b>Last-epoch and token-level tables</b></summary>

Entity-level F1 at the last epoch:

| Run | Seeds | Known | Unknown | All |
|---|:-:|---:|---:|---:|
| Fully supervised | 5 | 92.27 ± 0.48 | 64.93 ± 2.30 | 90.69 ± 0.36 |
| 5 % supervised only | 5 | 85.72 ± 1.08 | 0.00 ± 0.00 | 83.19 ± 1.05 |
| SimMatch + OOD + K-means | 5 | 68.03 ± 8.38 | 4.88 ± 2.47 | 53.64 ± 11.65 |
| Full SRE | 5 | 82.19 ± 2.07 | 21.38 ± 1.98 | 72.12 ± 2.43 |

Token-level macro F1 (secondary):

| Run | Seeds | Known | Unknown | All |
|---|:-:|---:|---:|---:|
| Fully supervised | 5 | 85.03 ± 1.04 | 65.97 ± 4.47 | 79.58 ± 1.29 |
| 5 % supervised only | 5 | 82.30 ± 0.58 | 0.00 ± 0.00 | 58.79 ± 0.42 |
| SimMatch + OOD + K-means | 5 | 78.89 ± 2.44 | 11.64 ± 2.43 | 59.68 ± 1.43 |
| Full SRE | 5 | 80.19 ± 1.45 | 29.81 ± 7.33 | 65.80 ± 2.53 |

</details>

### Training curves (seed 0)

**Full SRE**

![SRE training curves](results/figures/curves_sre.png)

<details>
<summary><b>Curves for the other runs</b></summary>

SimMatch-style baseline:
![B2 training curves](results/figures/curves_B2.png)

5 % supervised only:
![B1 training curves](results/figures/curves_B1.png)

Fully supervised:
![B0 training curves](results/figures/curves_B0.png)

</details>

In the seed 0 SRE plot:

- HEADER pseudo-label recall rises, while precision falls over training, most sharply for `B-HEADER`.
- The graph loss stays near 5 while the other losses fall to about 0.01 or lower. Even after scaling by β = 0.2 it dominates late training. Whether this hurts has not been tested.
- DTHR removes very little: at epoch 80 the graphs average about 3,671 edges before it and 3,668 after, with the same same-class share (0.819).
- Structural calibration lowers the same-class share to 0.790. It is also lower than plain k-NN at the last epoch of the other four seeds.

Final HEADER pseudo-label recall across the five seeds was 0.66 to 0.76. These diagnostics read training gold labels for reporting only.

### Confusion matrices (test words, seed 0)

| Full SRE | 5 % supervised only |
|:-:|:-:|
| ![SRE confusion matrix](results/figures/confusion_sre.png) | ![B1 confusion matrix](results/figures/confusion_B1.png) |

SRE recovers 61 % of `B-HEADER` and 66 % of `I-HEADER` words, but also turns 11 % of `B-QUESTION` words into `B-HEADER`.

## Ablation study

**Seed 0 only**, so that rows share a split:

| Configuration | Preset | Known | Unknown | All |
|---|---|---:|---:|---:|
| 5 % supervised only | `B1` | 85.16 | 0.00 | 82.67 |
| Baseline | `B2` | 79.48 | 6.90 | 71.65 |
| + PPE | `ppe` | 86.58 | 30.86 | **82.27** |
| + PPE + kNN | `knn` | 82.03 | 20.17 | 73.57 |
| + PPE + kNN + DTHR | `dthr` | 85.67 | 19.95 | 79.48 |
| + PPE + kNN + SC | `knn_sc` | 85.02 | 19.51 | 76.20 |
| + PPE + kNN + DTHR + SC | `sc` | 86.14 | 16.10 | 79.31 |
| Full SRE (+ class-level loss) | `sre` | 84.57 | **33.90** | 79.52 |
| Full SRE, literal Eq. 2 | `sre_eq2` | 83.27 | 10.22 | 74.20 |
| Full SRE without Eq. 6 | `sre_no_r` | 87.01 | 26.58 | 79.98 |

**Multi-seed rows available**

| Preset | Seeds | Known | Unknown | All |
|---|:-:|---:|---:|---:|
| `ppe` | 2 | 83.40 ± 4.49 | 26.28 ± 6.48 | 78.66 ± 5.10 |
| `knn` | 2 | 82.99 ± 1.36 | 21.30 ± 1.59 | 74.70 ± 1.60 |
| `sre` | 5 | 82.80 ± 1.66 | 23.34 ± 6.19 | 74.55 ± 3.71 |

The paper reports a gain at each added component. These runs **do not show that pattern**: PPE alone is competitive with or better than the full method. With one or two seeds per row and large seed variance, no component ranking is conclusive.

`dthr_s1` (stopped at epoch 50), `knn_sc_s1` (stopped at epoch 35) and 24 further ablation runs did not finish within the time limit.

---

## Demo: Document Key Information Extraction

All images and predictions below are **real outputs** of the full SRE model (seed 0, dev-selected checkpoint) on FUNSD test pages. The pages were chosen as the lowest-scoring page plus three random ones. HEADER was never labeled in training.

**Colour key:** 🟦 QUESTION · 🟩 ANSWER · 🟧 HEADER · ⬜ Other · 🟥 red outline = wrong

### Stage 1: Input document

Test page 26, a "Media Contact Sheet" form. The model input is the page image plus its words and boxes. The unannotated scan was not saved, so the **left half** below, with its ground-truth overlay, stands in for it.

![Test page 26: ground truth on the left, prediction on the right](results/figures/test_page_26.png)

### Stage 2: OCR and layout information

FUNSD already supplies the words and boxes, so no OCR runs in this evaluation. Each word has a box scaled to 0–1000, and words in the same text segment share one box. That ties text to position: a centred line at the top behaves like a title, a short text beside a blank line like a field name.

Examples from this page:

| Words | BIO labels | Entity |
|---|---|---|
| MEDIA · CONTACT · SHEET | `B-HEADER` `I-HEADER` `I-HEADER` | HEADER |
| Reason · for · Contact | `B-QUESTION` `I-QUESTION` `I-QUESTION` | QUESTION |

### Stage 3: Model processing

```mermaid
flowchart LR
    A["Words + boxes + page image"] --> B["LayoutLMv3"] --> C["128-d projection"] --> D["7-class classifier"] --> E["BIO labels → entities"]
```

Refinement (PPE and SR) shapes the weights **during training only**. It does not run at prediction time.

### Stage 4: Key information extraction

The **right half** of the image in Stage 1 shows the model's prediction. Every word on this page is predicted correctly, including the never-labeled header. It is an easy page and is not typical: see the failures below.

### Stage 5: Structured output

Real `demo.entities` output for test page 26. The notebook printed only the **first six** items of each type, so `QUESTION` is truncated.

```json
{
  "HEADER": ["MEDIA CONTACT SHEET"],
  "QUESTION": ["(Name)", "(Date)", "(Position)", "(Name)", "(Publication or station)", "Reason for Contact"],
  "ANSWER": []
}
```

### Ground truth and prediction side by side

Page 26 (100.0 % of words correct) is shown in Stage 1.

<details>
<summary><b>Page 24: 80.0 % of words correct (header over-prediction)</b></summary>

![Test page 24](results/figures/test_page_24.png)

The list numbers, "SMOKING" and a title block labeled Other are marked as HEADER.

```json
{
  "HEADER": ["1.", "2.", "3.", "SMOKING", "Marden - Kane, Inc.", "TRUE \"YOU FOUND IT\" SWEEPSTAKES SECOND PRIZE WINNER TRAVEL INFORMATION SHEET"],
  "QUESTION": ["NAME", "ADDRESS", "CITY", "STATE", "ZIP", "AGE"],
  "ANSWER": []
}
```

</details>

<details>
<summary><b>Page 48: 74.4 % of words correct (dense legal form)</b></summary>

![Test page 48](results/figures/test_page_48.png)

```json
{
  "HEADER": ["RECEIVED", "ORIGINAL", "PRENTICE HALL CORPORATE SERVICES", "United States Corporation Company", "The Prentice- Hall Corporation System, Inc.", "LORILLARD,"],
  "QUESTION": ["DATE:", "TO:", "ATTN:", "RE:", "via:", "Summons"],
  "ANSWER": ["x", "033052", "x", "X", "Collect", ")"]
}
```

</details>

<details>
<summary><b>Page 33: 35.0 % of words correct (worst page)</b></summary>

![Test page 33](results/figures/test_page_33.png)

Long answer rows are read as questions.

```json
{
  "HEADER": ["(STATE)", "DIRECT ACCOUNT STATUS REPORT"],
  "QUESTION": ["DIVISION:", "ACCOUNT:", "DATES:", "BRAND", "NOTE:", "ACTION"],
  "ANSWER": []
}
```

</details>

## Prediction and inference

```mermaid
flowchart LR
    A["Checkpoint sre_s0_best.pt"] --> B["Predictor: config-hash check"]
    C["FUNSD page, or uploaded image → Tesseract"] --> D["collate: windows, first sub-word positions"]
    B --> E["SREModel forward"]
    D --> E
    E --> F["argmax → BIO labels"] --> G["entities / draw"]
```

Checkpoints are not stored in this repository (`*.pt` is git-ignored). After training `sre` seed 0:

```python
from srekit import demo, experiments as ex
from srekit.config import make_config

processor, docs = ex.load_everything(make_config("sre", 0))
predictor = demo.Predictor("sre_results/sre_s0_best.pt")

doc = docs["test"][26]
labels = predictor(doc)
print(demo.entities(doc, labels))
demo.side_by_side(doc, labels).save("test_page_26.png")
```

**Gradio app (optional).** It was disabled (`RUN_DEMO = False`) in the saved run, so it is untested here. Install `gradio`, `pytesseract` and Tesseract, then set `RUN_DEMO = True` in an interactive notebook session. The launch call uses `share=True`, which creates a **public link**. Do not upload private documents through it.

Uploaded pages use Tesseract words and boxes, which differ from FUNSD annotations, so expect lower quality.

## Reproducibility

- Model and dataset revisions are pinned.
- `rng_for(...)` derives splits and augmentations from seed, epoch, page and view, so they survive a resume.
- Each run has a 12-character config hash; resuming with a different config is refused.
- Results are written as JSON and every table is generated from those files. To rebuild the main table from the committed results:

```bash
PYTHONPATH=src python -c "from srekit import experiments as ex; print(ex.results_table(ex.load_results('results/experiments')))"
```

- Checkpoints of the best model are kept only for `sre` and `B0`.
- Deterministic GPU kernels are not enforced, so expect small numeric differences.

**Gates that passed in the saved run**

| Gate | Result |
|---|---|
| Equation checks and `seqeval` agreement | PASS |
| Split check, all five seeds | PASS, no HEADER word labeled |
| Alignment, 30,595 words in three views | PASS |
| Overfit 5 pages for 150 steps | Loss 1.93 → 0.0205, entity F1 99.2 |
| Hidden-label scrambling | PASS |

## Deviations and limitations

### Deviations from the paper

| # | Topic | Paper | Here |
|---|---|---|---|
| 1 | Unknown detection | Distance to prototypes + GMM | Label density on layout blocks + GMM |
| 2 | Estimation schedule | Within the training loop | Unknown set fixed at the first SSL epoch; the model's own weak-view argmax can add to it |
| 3 | Unknown B/I | Unspecified | Box-start rule |
| 4 | Undecided words | None | Posterior 0.5–0.9 skipped, unless the model itself predicts HEADER |
| 5 | Confidence | Strong-view maximum | Replaced by the GMM posterior when that exceeds 0.9 and is higher |
| 6 | Eq. 3 | Negative as printed | Absolute value, clipped threshold |
| 7 | Eq. 7 | Sum | Mean over accepted words |
| 8 | Eqs. 14–15 | No minus sign; MLP written over graphs | InfoNCE; graph used as positive mask |
| 9 | SSL start | Not stated | After 15 supervised epochs |
| 10 | Optimiser | Adam | AdamW |
| 11 | Validation | Not stated | 20 dev pages |

The notebook comments attribute the augmentation rates and contrastive temperature to the authors' script, which was not re-checked for this README.

### Inconsistencies noticed in the paper

- In Tables 1, 3 and 4 the CORD and FUNSD headings or contents appear swapped. The last row of Table 3 matches Table 2 only after swapping.
- Section 4.1 calls FUNSD documents "receipts"; they are forms.
- Tables 10 and 13 give SRE All = 84.74, while Table 2 gives 84.35 for CORD.

### Limitations

- FUNSD only, at 5 % labels.
- Overall F1 is below the supervised-only baseline.
- Ablations are incomplete and mostly single-seed.
- The density rule depends on FUNSD's shared boxes and uniform sampling.
- The number of unknown classes (HEADER's two BIO tags) is assumed known.
- `B2` is a compact stand-in, not the official SimMatch code.

### Future work

1. Finish the ablation over five seeds.
2. Make selection use only the labeled budget.
3. Raise HEADER pseudo-label precision, for example by re-estimating unknown words during training.
4. Test a smaller β or a graph-loss ramp-up.
5. Test the reliability weight in both directions.
6. Evaluate on CORD and EPHOIE, and at 10 % and 20 % labels.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `No GPU. Set Settings > Accelerator…` | Enable GPU T4 x2 on Kaggle |
| `was made with a different config; refusing to resume` | Use a new output folder, or restore the original settings |
| `checkpoint was not made by this code version` | Load the checkpoint with the same `srekit` and config that wrote it |
| `time limit: stopped cleanly` | Attach the previous output and run again |
| `FAILED <run>_s<seed>` | Read the printed tail or `sre_results/<run>_s<seed>.log` |
| `non-finite loss` | Inspect the reported loss terms; try `--over '{"amp": false}'` with a new output folder |
| CUDA out of memory | Try `--over '{"batch_docs":4,"accum":2}'` with a new output folder; results may differ |
| Unauthenticated HF Hub warning | Optional: set `HF_TOKEN` |

## References and acknowledgements

1. Guo, P., Song, Y., Wang, B., et al. (2026). Class-Missing Semi-supervised document key information extraction via synergistic refinement estimation. *Information Processing and Management*, 63, 104335.
2. Huang, Y., Lv, T., Cui, L., Lu, Y., & Wei, F. (2022). LayoutLMv3: Pre-training for document AI with unified text and image masking. *ACM Multimedia*.
3. Jaume, G., Ekenel, H. K., & Thiran, J.-P. (2019). FUNSD: A dataset for form understanding in noisy scanned documents. *ICDAR Workshops*.
4. Zheng, M., et al. (2022). SimMatch: Semi-supervised learning with similarity matching. *CVPR*.
5. Snell, J., Swersky, K., & Zemel, R. (2017). Prototypical networks for few-shot learning. *NeurIPS*.
6. Wei, J., & Zou, K. (2019). EDA: Easy data augmentation techniques. *EMNLP-IJCNLP*.

```bibtex
@article{guo2026sre,
  title   = {Class-Missing Semi-supervised document key information extraction via synergistic refinement estimation},
  author  = {Guo, Pengcheng and Song, Yonghong and Wang, Boyu and Cao, Yankai and Ren, Jiayang and Ji, Chaojie and Liu, Jiahao and Zhang, Qi and Mao, Qiangqiang},
  journal = {Information Processing and Management},
  volume  = {63},
  pages   = {104335},
  year    = {2026},
  doi     = {10.1016/j.ipm.2025.104335}
}
```

**Acknowledgements.** Thanks to the paper's authors, the creators of FUNSD, Microsoft for LayoutLMv3, and the maintainers of the open-source libraries used.

**Usage terms.** FUNSD is distributed for non-commercial, research and educational use ([dataset page](https://guillaumejaume.github.io/FUNSD/)); the page images shown here fall under those terms. Check the [LayoutLMv3 model card](https://huggingface.co/microsoft/layoutlmv3-base) for the licence of the weights before any other use.

## Implementation and Documentation

**Uttam Kumar Singh**
