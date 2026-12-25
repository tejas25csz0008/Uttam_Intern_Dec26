"""Automated gates. Each function raises AssertionError on failure and prints what it verified."""
import copy, random
import numpy as np, torch
from .config import *
from .data import *
from .metrics import *
from .ppe import *
from . import graph as sr


def check_split(docs, split, cfg):
    T = docs["train"]; assert not set(split["dev"]) & set(split["train"]); assert not set(split["dev"]) & set(split["labeled"])
    lab = [T[d].gold[w] for d, ws in split["labeled"].items() for w in ws]
    print(f"train pages {len(split['train'])}  dev pages {len(split['dev'])}  test pages {len(docs['test'])}")
    for c in range(C):
        n = sum(T[d].gold.count(c) for d in split["train"]); k = lab.count(c)
        print(f"  {LABELS[c]:11s} words {n:5d}  labeled {k:4d}  ({100 * k / max(n, 1):.2f} %)")
        assert k == (0 if c in UNKNOWN else max(1, round(cfg.labeled_frac * n)))
    vis = visible_labels(T, split, cfg)
    if cfg.supervised != "full": assert not any(np.isin(v, UNKNOWN).any() for v in vis.values())
    print("PASS  no header word is labeled; every known class has its own 5 %")


def check_alignment(docs, aug, enc, processor, cfg):
    """No word lost, labels on the first sub-word, windows match the official processor, views joined by key only."""
    n = multi = 0
    for doc in docs["train"] + docs["test"]:
        views = {"original": aug.original(doc), "weak": aug.weak(doc, rng_for(1, doc.id)), "strong": aug.strong(doc, rng_for(2, doc.id))}
        for name, v in views.items():
            wins, loc = enc.windows(v)
            assert sorted(loc) == list(range(len(doc))), "word lost"
            at = {k: i for i, k in enumerate(v[2]) if k >= 0}
            for w, (wi, p) in loc.items():
                ids, bb = wins[wi]
                assert ids[p] == enc.pieces([v[0][at[w]]])[0][0] and bb[p] == doc.boxes[w]
                if name != "weak": assert v[0][at[w]] == doc.words[w]      # same original word in the paired view
            assert all(len(a) <= cfg.max_len for a, _ in wins)
            for i, k in enumerate(v[2]):
                if k < 0: assert v[1][i] == v[1][i - 1]                     # inserted word copies its neighbour's box
            if name == "original": multi += len(wins) > 1
            if name == "original" and len(wins) == 1:
                e = processor.tokenizer(doc.words, boxes=[list(b) for b in doc.boxes])
                assert e["input_ids"] == wins[0][0] and [tuple(b) for b in e["bbox"]] == wins[0][1]
        n += len(doc)
    print(f"PASS  {n} words, all kept in all 3 views; {multi} long pages use several windows; ids and boxes equal the official tokenizer")
    return n


def show_views(docs, aug, n=100, seed=0):
    r = random.Random(seed); rows = []
    cache = {}
    for _ in range(n):
        d = r.randrange(len(docs["train"])); doc = docs["train"][d]; w = r.randrange(len(doc))
        if d not in cache: cache[d] = (aug.weak(doc, rng_for(1, doc.id)), aug.strong(doc, rng_for(2, doc.id)))
        a, b = cache[d]; i = b[2].index(w); ins = b[0][i + 1] if i + 1 < len(b[2]) and b[2][i + 1] < 0 else ""
        rows.append((f"{doc.id}:{w}", doc.words[w], a[0][w], b[0][i], ins))
    print(f"{'key':14s} {'original':22s} {'weak':22s} {'strong':22s} inserted after it (strong)")
    for x in rows: print(f"{x[0]:14s} {x[1][:21]:22s} {x[2][:21]:22s} {x[3][:21]:22s} {x[4]}")


def check_maths():
    cfg = Config(); torch.manual_seed(0)
    # Eq. 1
    f = torch.tensor([[1., 0.], [1., 1.], [0., 2.]]); y = torch.tensor([0, 0, 3]); g = torch.stack([torch.tensor([1., 0.])] + [torch.tensor([5., 5.])] * 4)
    p = eq1_prototypes(f, y, g); w = torch.tensor([1.0, 2 ** -0.5]); assert torch.allclose(p[0], (w[:, None] * f[:2]).sum(0) / w.sum())
    assert torch.allclose(p[1], f[2]) and torch.allclose(p[2], g[2])
    # Eq. 3
    t, U = eq3_threshold(0.9, 0.05, cfg); assert abs(U - 0.9 / (abs(np.log(.05)) + 1e-5)) < 1e-9 and abs(t - (0.95 - U)) < 1e-9
    assert eq3_threshold(0.9, 0.6, cfg)[0] == 0.0
    # Eqs. 4-7
    P = torch.tensor([[.7, .3], [.5, .5], [.1, .9]]); assert torch.allclose(eq45_adjustment(P, torch.tensor([True, True, False]), cfg), torch.log(torch.tensor([.6, .4])))
    r = eq67_reliability(torch.tensor([1.0, 0.5]), cfg); assert abs(r[0] - 1.25) < 1e-3 and r[0] > r[1]
    # Eq. 8 on two separated groups
    x = torch.cat([torch.randn(8, 16) * .05 + torch.eye(16)[0], torch.randn(8, 16) * .05 + torch.eye(16)[1]])
    A = sr.eq8_knn(x, 3); assert (A == A.T).all() and not A.diag().any() and A.sum(1).min() >= 3 and not A[:8, 8:].any()
    # Eqs. 9-11: a deliberately wrong edge between the groups is removed, most good ones stay
    B = A.clone(); B[0, 15] = B[15, 0] = True; x = torch.cat([torch.randn(8, 16) * .2 + torch.eye(16)[0], torch.randn(8, 16) * .2 - torch.eye(16)[0]])
    D, xi = sr.eq9_11_dthr(x, B); assert not D[0, 15] and (D & ~B).sum() == 0 and D.sum() > 0 and 0 < xi < 16
    # Eqs. 12-13: chain 0-1-2 and pair 3-4 share class 1 -> only the chain survives; 5-6 is another class; 2-5 crosses classes
    A = torch.zeros(7, 7, dtype=torch.bool)
    for a, b in ((0, 1), (1, 2), (3, 4), (5, 6), (2, 5)): A[a, b] = A[b, a] = True
    S = sr.eq12_13_sc(A, torch.tensor([1, 1, 1, 1, 1, 0, 0])); e = {(a, b) for a, b in S.nonzero().tolist() if a < b}; assert e == {(0, 1), (0, 2), (1, 2), (5, 6)}
    # Eqs. 14-15: agreeing views score lower, and the loss is positive
    good, bad = sr.graph_nce(x, x, S.new_zeros(16, 16), .07), sr.graph_nce(x, x.flip(0), S.new_zeros(16, 16), .07); assert 0 < good < bad
    # metrics agree with seqeval
    from seqeval.metrics import f1_score
    rs = np.random.RandomState(0); G = [rs.randint(0, C, 60).tolist() for _ in range(5)]; Q = [[a if rs.rand() < .8 else int(rs.randint(C)) for a in s] for s in G]
    assert abs(entity_scores(G, Q)["All"]["f1"] - 100 * f1_score([[LABELS[i] for i in s] for s in G], [[LABELS[i] for i in s] for s in Q])) < 1e-9
    # changing header words cannot change the selection score
    H = [[(UNKNOWN[1] if b in KNOWN else KNOWN[0]) if a in UNKNOWN else b for a, b in zip(s, q)] for s, q in zip(G, Q)]
    assert dev_known_score(G, Q) == dev_known_score(G, H)
    print("PASS  Eqs. 1, 3-15, seqeval agreement and header-blind model selection")


def check_no_leakage(tr):
    """Scramble every hidden training label and every test label: pseudo-labels, thresholds and losses must not move."""
    def snapshot():
        seed_all(7); tr.model.eval(); est = tr.estimate(0); seed_all(7); tr.model.train()
        with torch.no_grad(): L, rec, aux = tr.losses(tr.items(tr.split["train"][:4]), 0, est)
        tr.model.train(); return est["unk"].cpu(), est["name"].cpu(), aux["pseudo"].cpu(), rec
    a = snapshot(); saved = {}; r = random.Random(0)
    for sp in ("train", "test"):
        for i, doc in enumerate(tr.docs[sp]):
            saved[sp, i] = doc.gold; lab = set(tr.split["labeled"].get(i, ())) if sp == "train" else set()
            doc.gold = [y if w in lab else r.randrange(C) for w, y in enumerate(doc.gold)]
    tr.vis = visible_labels(tr.docs["train"], tr.split, tr.cfg)
    try: b = snapshot()
    finally:
        for (sp, i), g in saved.items(): tr.docs[sp][i].gold = g
        tr.vis = visible_labels(tr.docs["train"], tr.split, tr.cfg)
    assert all(torch.equal(x, y) for x, y in zip(a[:3], b[:3])) and all(abs(a[3][k] - b[3][k]) < 1e-5 for k in a[3]), "hidden labels influence training"
    print("PASS  scrambling all hidden labels leaves pseudo-labels, thresholds and losses unchanged")


def overfit_gate(docs, processor, out_dir, device, steps=150, strict=True):
    """Phase 3 gate: the fully supervised pipeline must be able to memorise 5 pages."""
    from .train import Trainer
    cfg = make_config("B0", 0, limit_docs=5, batch_docs=5, dropout=0.0); tr = Trainer(cfg, docs, processor, out_dir, device)
    for g in tr.opt.param_groups: g["lr"] = 5e-5
    tr.model.train(); it = tr.items(tr.split["train"][:5]); L = []
    for i in range(steps):
        loss, rec, _ = tr.losses(it, 0, None); tr.scaler.scale(loss).backward(); tr.scaler.step(tr.opt); tr.scaler.update(); tr.opt.zero_grad(); L.append(rec["sup"])
    s = entity_scores([d.gold for _, d in it], tr.predict([d for _, d in it]))["All"]["f1"]
    print(f"5 training pages after {steps} steps: loss {L[0]:.2f} -> {L[-1]:.4f}, entity F1 {s:.1f}")
    if strict: assert s > 95, "the pipeline cannot memorise 5 pages: stop and debug before spending GPU hours"; print("PASS")
