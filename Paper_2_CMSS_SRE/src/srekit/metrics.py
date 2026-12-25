"""Entity-level (primary) and token-level (secondary) scores. They are never mixed in one table."""
import itertools
import numpy as np
from seqeval.metrics.sequence_labeling import get_entities
from .config import *


def prf(tp, np_, ng):
    p, r = tp / max(np_, 1), tp / max(ng, 1)
    return dict(p=100 * p, r=100 * r, f1=100 * (2 * p * r / (p + r) if p + r else 0.0), n=ng)


def entity_scores(gold, pred):
    """gold / pred: lists (one per page) of label-id sequences."""
    G, P = set(), set()
    for i, (g, p) in enumerate(zip(gold, pred)):
        assert len(g) == len(p)
        G |= {(i, *e) for e in get_entities([LABELS[y] for y in g])}
        P |= {(i, *e) for e in get_entities([LABELS[y] for y in p])}
    def pick(types):
        g, p = {e for e in G if e[1] in types}, {e for e in P if e[1] in types}
        return prf(len(g & p), len(p), len(g))
    return {"Known": pick(KNOWN_ENTITIES), "Unknown": pick(UNKNOWN_ENTITIES), "All": pick(KNOWN_ENTITIES + UNKNOWN_ENTITIES),
            "QUESTION": pick(("QUESTION",)), "ANSWER": pick(("ANSWER",)), "HEADER": pick(("HEADER",))}


def confusion(gold, pred):
    m = np.zeros((C, C), int)
    np.add.at(m, (np.concatenate([np.asarray(g) for g in gold]), np.concatenate([np.asarray(p) for p in pred])), 1)
    return m


def token_scores(gold, pred):
    m = confusion(gold, pred)
    f = [prf(m[c, c], m[:, c].sum(), m[c].sum())["f1"] for c in range(C)]
    return dict(per_class=dict(zip(LABELS, f)), Known=float(np.mean([f[c] for c in KNOWN])),
                Unknown=float(np.mean([f[c] for c in UNKNOWN])), All=float(np.mean(f)), confusion=m.tolist())


def hungarian_scores(gold, pred):
    """EVALUATION ONLY - uses test labels to decide which unknown output is called B- and which I-."""
    m = confusion(gold, pred)
    best = max(itertools.permutations(UNKNOWN), key=lambda q: sum(m[t, u] for u, t in zip(UNKNOWN, q)))
    mp = dict(zip(UNKNOWN, best))
    return entity_scores(gold, [[mp.get(int(y), int(y)) for y in p] for p in pred])


def dev_known_score(gold, pred):
    """Model selection. Unknown-class words are removed first, so HEADER labels cannot influence the choice."""
    keep = [[i for i, y in enumerate(g) if y in KNOWN] for g in gold]
    g2 = [[g[i] for i in k] for g, k in zip(gold, keep)]
    p2 = [[p[i] for i in k] for p, k in zip(pred, keep)]
    return entity_scores(g2, p2)["Known"]["f1"]
