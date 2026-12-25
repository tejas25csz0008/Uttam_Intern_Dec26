"""Phase 6: command line for one run, two-GPU scheduler, results table, plots."""
import argparse, glob, json, os, shutil, subprocess, sys, time
import numpy as np
from .config import *

# Known / Unknown / All F1 on FUNSD. SRE, SimMatch and fully supervised: Table 2. Ablation rows: Table 3, whose
# FUNSD and CORD headings are swapped (its last row only agrees with Table 2 after swapping them back).
PAPER = {"B0": (93.03, 63.88, 90.71), "B2": (43.78, 24.32, 42.63), "ppe": (48.56, 31.43, 47.54), "knn": (50.23, 33.27, 49.23),
         "dthr": (52.37, 34.61, 51.32), "knn_sc": (54.56, 36.26, 53.47), "sc": (57.84, 38.02, 56.67), "sre": (62.14, 40.34, 60.82)}
TABLE = [("B0", "Fully supervised (upper bound)"), ("B1", "5 % supervised only"), ("B2", "Baseline: SimMatch + OOD + K-means"),
         ("ppe", "+ PPE"), ("knn", "+ PPE + kNN"), ("dthr", "+ PPE + kNN + DTHR"), ("knn_sc", "+ PPE + kNN + SC"),
         ("sc", "+ PPE + kNN + DTHR + SC"), ("sre", "Full SRE (+ ML)"), ("sre_eq2", "Full SRE, Eq. 2 read literally"), ("sre_no_r", "Full SRE without Eq. 6")]


def find_inputs(out_dir, root="/kaggle/input"):
    """Copies result files of an earlier version of this notebook (attached as input) into out_dir. Hashes are checked on load."""
    n = 0
    for p in glob.glob(f"{root}/**/sre_results/*", recursive=True):
        q = os.path.join(out_dir, os.path.basename(p))
        if os.path.isfile(p) and not os.path.exists(q): shutil.copy(p, q + ".tmp"); os.replace(q + ".tmp", q); n += 1
    print(f"{n} result files copied from attached inputs" if n else "no earlier results attached; starting fresh")


def launch(jobs, out_dir, overrides, deadline, gpus):
    """Runs (run, seed) jobs in order, one separate process per GPU. Finished jobs are skipped, unfinished ones resume."""
    jobs, live = list(jobs), {}
    # the parent already downloaded model and data, so the workers read the local cache
    env0 = dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTHONPATH=os.getcwd() + os.pathsep + os.environ.get("PYTHONPATH", ""))
    failed = []
    while jobs or live:
        for g in gpus:
            if g not in live and jobs and time.time() < deadline:
                run, seed = jobs.pop(0); log = f"{out_dir}/{run}_s{seed}.log"
                cmd = [sys.executable, "-m", "srekit.experiments", "--run", run, "--seed", str(seed), "--out", out_dir,
                       "--deadline", str(deadline), "--over", json.dumps(overrides)]
                f = open(log, "a"); env = dict(env0) if g is None else dict(env0, CUDA_VISIBLE_DEVICES=str(g))
                live[g] = (subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env), run, seed, log, os.path.getsize(log))
                print(f"start {run}_s{seed} on GPU {g}", flush=True)
        for g, (p, run, seed, log, pos) in list(live.items()):
            done = p.poll() is not None
            with open(log) as f: f.seek(pos); new = f.read(); pos = f.tell()
            for l in new.splitlines():
                if l.startswith("[") or "Error" in l: print(l, flush=True)
            live[g] = (p, run, seed, log, pos)
            if done:
                del live[g]
                if p.returncode:
                    failed.append((run, seed)); print(f"FAILED {run}_s{seed}; last lines of its log:\n" + "".join(open(log).readlines()[-25:]), flush=True)
        if jobs and not live and time.time() >= deadline: print("time limit: not started ->", jobs); break
        time.sleep(3)
    return failed


def load_results(out_dir):
    R = {}
    for p in glob.glob(f"{out_dir}/*.json"):
        if os.path.basename(p).startswith("split"): continue
        r = json.load(open(p))
        if r.get("done"): R[r["cfg"]["run"], r["cfg"]["seed"]] = r
    return R


def results_table(R, which="test_best", level="entity"):
    """Every measured number comes from a saved json file. Mean and sample standard deviation over seeds."""
    L = ["| Run | Seeds | Known F1 | Unknown F1 | All F1 |" + (" Paper (Known / Unknown / All) |" if level == "entity" else ""),
         "|---|---|---|---|---|" + ("---|" if level == "entity" else "")]
    for run, name in TABLE:
        rs = [r for (a, _), r in sorted(R.items()) if a == run]; c = []
        for k in ("Known", "Unknown", "All"):
            v = [r[which][level][k] if level == "token" else r[which][level][k]["f1"] for r in rs]
            c.append("not run" if not v else f"{np.mean(v):.2f}" + (f" ± {np.std(v, ddof=1):.2f}" if len(v) > 1 else ""))
        p = " / ".join(f"{x:.2f}" for x in PAPER[run]) if run in PAPER else "not reported"
        L.append(f"| {name} | {len(rs)} | " + " | ".join(c) + " |" + (f" {p} |" if level == "entity" else ""))
    return "\n".join(L)


def plot_run(r, path):
    import matplotlib; import matplotlib.pyplot as plt
    h = r["hist"]; e = [x["epoch"] for x in h]; fig, ax = plt.subplots(1, 4, figsize=(19, 3.8))
    for k, n in (("sup", "supervised"), ("un", "unsupervised"), ("mul", "graph")):
        if any(k in x for x in h): ax[0].plot([x["epoch"] for x in h if k in x], [x[k] for x in h if k in x], label=n)
    ax[0].set_title("Loss terms"); ax[0].legend(); ax[0].set_yscale("log")
    d = [x for x in h if "dev_known" in x]; ax[1].plot([x["epoch"] for x in d], [x["dev_known"] for x in d], marker="o"); ax[1].axvline(r["best_epoch"], ls="--", c="gray")
    ax[1].set_title("Dev known-class F1 (dashed: selected epoch)")
    g = [x for x in h if "diag" in x]
    for l, c in (("B-HEADER", "tab:orange"), ("I-HEADER", "tab:red")):
        ax[2].plot([x["epoch"] for x in g], [x["diag"]["per_class"][l]["recall"] for x in g], c=c, label=l + " recall")
        ax[2].plot([x["epoch"] for x in g], [x["diag"]["per_class"][l]["precision"] for x in g], c=c, ls=":", label=l + " precision")
    ax[2].set_title("Header pseudo-labels (diagnostic)"); ax[2].set_ylim(0, 1)
    if g: ax[2].legend(fontsize=8)
    for k in ("knn", "dthr", "sc"):
        q = [x for x in g if k in x["diag"]["edges"]]
        if q: ax[3].plot([x["epoch"] for x in q], [x["diag"]["edges"][k]["same_class"] for x in q], label=k)
    ax[3].set_title("Edges joining the same true class (diagnostic)")
    if ax[3].lines: ax[3].legend()
    for a in ax: a.set_xlabel("epoch"); a.grid(alpha=.3)
    fig.suptitle(f"{r['cfg']['run']}, seed {r['cfg']['seed']}"); fig.tight_layout(); fig.savefig(path, dpi=110); return fig


def plot_confusion(r, path):
    import matplotlib.pyplot as plt
    m = np.array(r["test_best"]["token"]["confusion"], float); q = m / np.maximum(m.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.2, 5.2)); ax.imshow(q, cmap="Blues", vmin=0, vmax=1)
    for i in range(C):
        for j in range(C): ax.text(j, i, f"{q[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if q[i, j] > .5 else "black")
    ax.set_xticks(range(C), LABELS, rotation=40, ha="right"); ax.set_yticks(range(C), LABELS); ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"Test words, row-normalised: {r['cfg']['run']}, seed {r['cfg']['seed']}"); fig.tight_layout(); fig.savefig(path, dpi=110); return fig


def load_everything(cfg):
    from transformers import AutoProcessor
    from .data import load_docs
    p = AutoProcessor.from_pretrained(cfg.model_name, revision=cfg.model_rev, apply_ocr=False)
    return p, load_docs(cfg, p)


def main():
    a = argparse.ArgumentParser(); a.add_argument("--run"); a.add_argument("--seed", type=int); a.add_argument("--out")
    a.add_argument("--deadline", type=float, default=0); a.add_argument("--over", default="{}"); a = a.parse_args()
    import torch
    from .train import Trainer
    cfg = make_config(a.run, a.seed, **json.loads(a.over)); p, docs = load_everything(cfg)
    log = lambda s: print(s, flush=True)
    Trainer(cfg, docs, p, a.out, "cuda:0" if torch.cuda.is_available() else "cpu", log).fit(a.deadline or None)


if __name__ == "__main__": main()
