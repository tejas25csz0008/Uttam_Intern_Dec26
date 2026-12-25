"""Phases 1-2: FUNSD, the class-missing split, augmentation, sliding windows and key-based alignment."""
import json, os
from collections import Counter
import numpy as np
import torch
from .config import *


class Doc:
    """One page. `gold` is used for the split, for evaluation and for diagnostics only."""
    __slots__ = ("id", "split", "words", "boxes", "gold", "image", "size", "pixels")
    def __init__(s, **k):
        for a, v in k.items(): setattr(s, a, v)
    def __len__(s): return len(s.words)


def load_docs(cfg, processor):
    from datasets import load_dataset
    ds = load_dataset(cfg.data_name, revision=cfg.data_rev)
    assert ds["train"].features["ner_tags"].feature.names == LABELS, "unexpected label order"
    out = {}
    for split in ("train", "test"):
        docs = []
        for i, x in enumerate(ds[split]):
            im = x["image"].convert("RGB")
            px = processor.image_processor(im, return_tensors="pt")["pixel_values"][0]
            assert len(x["tokens"]) == len(x["bboxes"]) == len(x["ner_tags"]) > 0
            docs.append(Doc(id=f"{split}-{i}", split=split, words=list(x["tokens"]),
                            boxes=[tuple(b) for b in x["bboxes"]], gold=list(x["ner_tags"]),
                            image=im.convert("L") if split == "test" else None, size=im.size, pixels=px))
        out[split] = docs[:cfg.limit_docs] if split == "test" and cfg.limit_docs else docs
    return out


def make_split(train_docs, cfg):
    """Returns {dev: [doc idx], train: [doc idx], labeled: {doc idx: [word idx]}}.
    5 % of EACH known class is drawn separately; no unknown-class word can be drawn."""
    order = list(range(len(train_docs)))
    rng_for("dev", cfg.seed).shuffle(order)
    if cfg.limit_docs: order = order[:cfg.limit_docs + max(2, cfg.limit_docs // 3)]
    n_dev = cfg.n_dev if not cfg.limit_docs else max(2, cfg.limit_docs // 3)
    dev, train = sorted(order[:n_dev]), sorted(order[n_dev:])
    labeled = {d: [] for d in train}
    for c in KNOWN:
        pool = [(d, w) for d in train for w, y in enumerate(train_docs[d].gold) if y == c]
        for d, w in rng_for("lab", cfg.seed, c).sample(pool, max(1, round(cfg.labeled_frac * len(pool)))):
            labeled[d].append(w)
    return dict(dev=dev, train=train, labeled={d: sorted(v) for d, v in labeled.items()})


def visible_labels(docs, split, cfg):
    """The ONLY labels that training code receives: gold for labeled words, -1 everywhere else."""
    vis = {}
    for d in split["train"]:
        y = np.full(len(docs[d]), -1, dtype=np.int64)
        idx = range(len(docs[d])) if cfg.supervised == "full" else split["labeled"][d]
        for w in idx: y[w] = docs[d].gold[w]
        vis[d] = y
    return vis


# ---------------------------------------------------------------- augmentation
def ensure_wordnet():
    import nltk, urllib.request, zipfile
    from nltk.corpus import wordnet as wn
    root = os.path.join("/kaggle/temp" if os.path.isdir("/kaggle") else os.path.expanduser("~"), "nltk_data")
    if root not in nltk.data.path: nltk.data.path.append(root)
    try:
        wn.synsets("test")
    except LookupError:
        os.makedirs(root + "/corpora", exist_ok=True)
        zp = root + "/corpora/wordnet.zip"
        urllib.request.urlretrieve("https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip", zp)
        with zipfile.ZipFile(zp) as z: z.extractall(root + "/corpora")
        wn.synsets("test")
    return wn


class Augmenter:
    """A view = (words, boxes, keys). keys[i] = original word index, or -1 for an inserted word."""
    def __init__(self, cfg):
        self.cfg, self.wn, self.cache = cfg, ensure_wordnet(), {}

    def synonyms(self, word):
        if word not in self.cache:
            core, s = word.lower(), set()
            if core.isalpha() and len(core) > 2:
                for syn in self.wn.synsets(core):
                    s |= {l for l in syn.lemma_names() if l.isalpha() and l.lower() != core}
            self.cache[word] = sorted(s)
        return self.cache[word]

    @staticmethod
    def _case(src, new):
        return new.upper() if src.isupper() and len(src) > 1 else new.capitalize() if src[:1].isupper() else new.lower()

    def original(self, doc):
        return list(doc.words), list(doc.boxes), list(range(len(doc)))

    def weak(self, doc, rng):
        """Synonym replacement: length and order never change."""
        words, boxes, keys = self.original(doc)
        cand = [i for i, w in enumerate(words) if self.synonyms(w)]
        rng.shuffle(cand)
        for i in cand[:max(1, round(self.cfg.weak_rate * len(words)))]:
            words[i] = self._case(words[i], rng.choice(self.synonyms(words[i])))
        return words, boxes, keys

    def strong(self, doc, rng):
        """Random insertion (EDA): a synonym of a random word goes after a random word and copies that neighbour's box."""
        words, boxes, keys = self.original(doc)
        cand = [w for w in words if self.synonyms(w)]
        for _ in range(max(1, round(self.cfg.strong_rate * len(words))) if cand else 0):
            src = rng.choice(cand); new = self._case(src, rng.choice(self.synonyms(src)))
            p = rng.randrange(len(words))
            words.insert(p + 1, new); boxes.insert(p + 1, boxes[p]); keys.insert(p + 1, -1)
        return words, boxes, keys


# ---------------------------------------------------------------- windows
class Encoder:
    """Turns a view into overlapping windows and records where the first sub-word of every keyed word sits."""
    def __init__(self, tokenizer, cfg):
        self.tok, self.cfg, self.cache = tokenizer, cfg, {}
        self.cls, self.sep, self.pad = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id

    def pieces(self, words):
        new = [w for w in dict.fromkeys(words) if w not in self.cache]
        if new:
            enc = self.tok([[w] for w in new], boxes=[[[0, 0, 0, 0]]] * len(new), add_special_tokens=False)["input_ids"]
            for w, ids in zip(new, enc): self.cache[w] = list(ids)[:64] or [self.tok.unk_token_id]
        return [self.cache[w] for w in words]

    def windows(self, view):
        words, boxes, keys = view
        P = self.pieces(words); n = len(words); room = self.cfg.max_len - 2
        spans, s = [], 0
        while True:
            e, used = s, 0
            while e < n and used + len(P[e]) <= room: used += len(P[e]); e += 1
            spans.append((s, e))
            if e >= n: break
            s2, back = e, 0
            while s2 - 1 > s and back + len(P[s2 - 1]) <= self.cfg.overlap: s2 -= 1; back += len(P[s2])
            s = s2
        wins, best = [], {}
        for wi, (s, e) in enumerate(spans):
            ids, bb, start = [self.cls], [(0, 0, 0, 0)], {}
            for i in range(s, e):
                start[i] = len(ids); ids += P[i]; bb += [boxes[i]] * len(P[i])
            ids.append(self.sep); bb.append((0, 0, 0, 0)); wins.append((ids, bb))
            for i in range(s, e):
                if keys[i] < 0: continue
                left = 10**9 if s == 0 else start[i]                       # context to the left / right of the word
                right = 10**9 if e == n else len(ids) - start[i]
                q = min(left, right)
                if keys[i] not in best or q > best[keys[i]][0]: best[keys[i]] = (q, wi, start[i])
        return wins, {k: (wi, p) for k, (q, wi, p) in best.items()}


def collate(docs, views, enc, device):
    """docs: list of (doc index, Doc). views: one view per doc. Rows of the gather index follow the ORIGINAL
    word order of every doc, so row r is the same (doc, word) for every view of the same docs."""
    ids, bb, px, where = [], [], [], []
    for (d, doc), v in zip(docs, views):
        wins, loc = enc.windows(v)
        assert len(loc) == len(doc), "a word was lost"
        where += [(len(ids) + loc[w][0], loc[w][1]) for w in range(len(doc))]
        for a, b in wins: ids.append(a); bb.append(b); px.append(doc.pixels)
    L = max(map(len, ids))
    I = torch.full((len(ids), L), enc.pad); M = torch.zeros(len(ids), L, dtype=torch.long); B = torch.zeros(len(ids), L, 4, dtype=torch.long)
    for i, (a, b) in enumerate(zip(ids, bb)):
        I[i, :len(a)] = torch.tensor(a); M[i, :len(a)] = 1; B[i, :len(a)] = torch.tensor(b)
    w = torch.tensor(where)
    return dict(input_ids=I.to(device), attention_mask=M.to(device), bbox=B.to(device),
                pixel_values=torch.stack(px).to(device), win=w[:, 0].to(device), pos=w[:, 1].to(device))


def batch_keys(docs):
    return [(d, w) for d, doc in docs for w in range(len(doc))]
