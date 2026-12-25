"""Configuration, run presets, seeding and small utilities."""
import dataclasses, hashlib, json, os, random, time
from dataclasses import dataclass
import numpy as np
import torch

CODE_VERSION = "1.0"
LABELS = ["O", "B-HEADER", "I-HEADER", "B-QUESTION", "I-QUESTION", "B-ANSWER", "I-ANSWER"]
L2I = {l: i for i, l in enumerate(LABELS)}
C = len(LABELS)
KNOWN = [L2I[l] for l in ("O", "B-QUESTION", "I-QUESTION", "B-ANSWER", "I-ANSWER")]
UNKNOWN = [L2I["B-HEADER"], L2I["I-HEADER"]]
B_UNK, I_UNK = UNKNOWN
KNOWN_ENTITIES, UNKNOWN_ENTITIES = ("QUESTION", "ANSWER"), ("HEADER",)


@dataclass
class Config:
    # ---- identity
    run: str = "sre"
    seed: int = 0
    # ---- data (Phase 1)
    model_name: str = "microsoft/layoutlmv3-base"
    model_rev: str = "cfbbbff0762e6aab37086fdd4739ad14fe7d5db4"
    data_name: str = "nielsr/funsd-layoutlmv3"
    data_rev: str = "ccd2a77745b0dc9f154a91db1219ec05c86ce7ec"
    labeled_frac: float = 0.05
    n_dev: int = 20                 # ASSUMPTION A1
    max_len: int = 512
    overlap: int = 128              # sub-words shared by neighbouring windows
    # ---- augmentation (Phase 2). Rates from the authors' script (w_ratio, s_ratio)
    weak_rate: float = 0.05
    strong_rate: float = 0.10
    # ---- optimisation (Phase 3)
    lr: float = 2e-5
    weight_decay: float = 1e-2
    batch_docs: int = 8
    accum: int = 1
    epochs: int = 80
    warmup_epochs: int = 15         # LR warm-up AND supervised-only epochs, ASSUMPTION A3
    grad_clip: float = 1.0
    dropout: float = 0.1
    amp: bool = True
    grad_ckpt: bool = True
    proj_dim: int = 128
    # ---- method switches
    supervised: str = "partial"     # "partial" = 5 % of known classes, "full" = every label (B0 only)
    ssl: str = "sre"                # "none" | "simmatch" (B2) | "sre"
    graph: str = "sc"               # "none" | "knn" | "dthr" | "knn_sc" | "sc" (= knn + dthr + sc)
    multi_level: bool = True        # add the class-level graph loss (+ML)
    reliability: bool = True        # Eqs. 6-7 on/off
    logit_adjust: bool = True       # Eqs. 4-5 on/off
    # ---- PPE (Phase 4)
    tau: float = 0.95
    nu: float = 1e-5
    unk_rule: str = "density"       # "density" (ASSUMPTION A5) | "distance" (Eq. 2 taken literally)
    unk_post: float = 0.9           # GMM posterior needed for an unknown pseudo-label; 0.5-0.9 stays undecided
    mid_layer: int = 8              # encoder layer whose features feed the density rule
    T: float = 2.0
    R: float = 0.4
    # ---- SR (Phase 5)
    k: int = 5
    alpha: float = 0.6
    gamma: float = 0.5
    beta: float = 0.2
    nce_temp: float = 0.07          # value in the authors' script
    # ---- evaluation / selection
    eval_every: int = 5
    select_from: int = 30           # earliest epoch eligible as "best"
    limit_docs: int = 0             # smoke mode only: 0 = use everything

    def hash(self):
        d = dataclasses.asdict(self); d["code"] = CODE_VERSION
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]

    @property
    def tag(self):
        return f"{self.run}_s{self.seed}"


# B2 is also the "baseline" row of the ablation; every later row adds one part.
PRESETS = {
    "B0":   dict(supervised="full", ssl="none"),
    "B1":   dict(ssl="none"),
    "B2":   dict(ssl="simmatch"),
    "ppe":  dict(graph="none", multi_level=False),
    "knn":  dict(graph="knn", multi_level=False),
    "dthr": dict(graph="dthr", multi_level=False),
    "knn_sc": dict(graph="knn_sc", multi_level=False),
    "sc":   dict(graph="sc", multi_level=False),
    "sre":  dict(graph="sc", multi_level=True),
    "sre_eq2": dict(graph="sc", multi_level=True, unk_rule="distance"),
    "sre_no_r": dict(graph="sc", multi_level=True, reliability=False),
}


def make_config(run, seed=0, **over):
    return Config(run=run, seed=seed, **{**PRESETS[run], **over})


def seed_all(s):
    random.seed(s); np.random.seed(s % 2**32); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def rng_for(*parts):
    """Independent, reproducible stream: the same (seed, epoch, doc, view) gives the same result after a resume."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def atomic_save(obj, path):
    tmp = path + ".tmp"; torch.save(obj, tmp); os.replace(tmp, path)


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f: json.dump(obj, f, indent=1)
    os.replace(tmp, path)
