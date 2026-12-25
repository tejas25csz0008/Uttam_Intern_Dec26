"""Training loop, estimation step, checkpoints, diagnostics (Phases 3-6)."""
import json, math, os, time
from collections import defaultdict
import numpy as np, torch, torch.nn.functional as F
from .config import *
from .data import *
from .model import SREModel, param_groups
from .metrics import *
from .ppe import *
from .ppe import ESTIMATORS
from . import graph as sr

KEEP_WEIGHTS = ("sre", "B0")


def lr_factor(step, warm, total):
    if step < warm: return (step + 1) / max(1, warm)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))


class Trainer:
    def __init__(self, cfg, docs, processor, out_dir, device="cuda:0", log=print):
        self.cfg, self.docs, self.device, self.log = cfg, docs, torch.device(device), log
        self.out = out_dir; os.makedirs(out_dir, exist_ok=True)
        seed_all(cfg.seed)
        self.split = make_split(docs["train"], cfg)
        self.vis = visible_labels(docs["train"], self.split, cfg)       # the only labels the losses can see
        atomic_json(self.split, f"{out_dir}/split_s{cfg.seed}.json")
        self.aug, self.enc = Augmenter(cfg), Encoder(processor.tokenizer, cfg)
        self.model = SREModel(cfg).to(self.device)
        self.starts = {d: run_starts(docs["train"][d].boxes) for d in self.split["train"]}
        self.batches = math.ceil(len(self.split["train"]) / cfg.batch_docs)
        self.steps_per_epoch = math.ceil(self.batches / cfg.accum)       # real optimizer steps
        self.total = cfg.epochs * self.steps_per_epoch
        self.opt = torch.optim.AdamW(param_groups(self.model, cfg.weight_decay), lr=cfg.lr)
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: lr_factor(s, cfg.warmup_epochs * self.steps_per_epoch, self.total))
        self.use_amp = cfg.amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.epoch, self.best, self.hist, self.post = 0, -1.0, [], None

    # ------------------------------------------------------------ helpers
    def autocast(self):
        if self.device.type == "cuda": return torch.autocast("cuda", torch.float16, enabled=self.use_amp)
        return torch.autocast("cpu", torch.bfloat16, enabled=self.cfg.amp)

    def items(self, idx): return [(d, self.docs["train"][d]) for d in idx]

    def view(self, items, kind, ep):
        f = getattr(self.aug, kind)
        vs = [f(doc) if kind == "original" else f(doc, rng_for(self.cfg.seed, ep, doc.id, kind)) for _, doc in items]
        return collate(items, vs, self.enc, self.device)

    def forward(self, batch):
        with self.autocast(): return self.model(batch)

    @torch.no_grad()
    def predict(self, docs):
        self.model.eval(); out = []
        for s in range(0, len(docs), 4):
            it = list(enumerate(docs[s:s + 4]))
            y = self.forward(collate(it, [self.aug.original(d) for _, d in it], self.enc, self.device))[1].argmax(1).tolist()
            for _, d in it: out.append(y[:len(d)]); y = y[len(d):]
        return out

    # ------------------------------------------------------------ once per epoch: prototypes and known / unknown split
    @torch.no_grad()
    def estimate(self, ep, post=None):
        self.model.eval(); keep = defaultdict(list); order = self.split["train"]; rows, n, nb = {}, 0, 0
        for s in range(0, len(order), self.cfg.batch_docs):
            it = self.items(order[s:s + self.cfg.batch_docs]); b = self.view(it, "weak", ep)
            _, l, z = self.forward(b)
            keep["z"].append(z); keep["pw"].append(l.softmax(1)); keep["mid"].append(self.model.mid[b["win"], b["pos"]].float())
            keep["sizes"].append(len(z))
            for d, x in it:
                st = self.starts[d]; keep["y"].append(self.vis[d]); keep["start"].append(st); keep["page"].append(np.full(len(x), d))
                keep["block"].append(np.cumsum(st) - 1 + nb); nb += int(st.sum()); rows[d] = slice(n, n + len(x)); n += len(x)
        e = {k: torch.cat(v) if k in ("z", "pw", "mid") else v if k == "sizes" else np.concatenate(v) for k, v in keep.items()}
        est = ESTIMATORS[self.cfg.ssl](e, self.cfg, post); est["row"] = rows
        return est

    # ------------------------------------------------------------ one batch
    def losses(self, it, ep, est):
        cfg = self.cfg
        y = torch.tensor(np.concatenate([self.vis[d] for d, _ in it]), device=self.device)
        _, lo, _ = self.forward(self.view(it, "original", ep))
        L = F.cross_entropy(lo, y, ignore_index=-1) if (y >= 0).any() else lo.sum() * 0.0
        rec = dict(sup=L.item())
        if est is None: return L, rec, None
        with torch.no_grad():
            self.model.eval(); _, lw, zw = self.forward(self.view(it, "weak", ep)); self.model.train()
        _, ls, zs = self.forward(self.view(it, "strong", ep))
        rows = torch.cat([torch.arange(est["row"][d].start, est["row"][d].stop) for d, _ in it]).to(self.device)
        unk, skip, name = est["unk"][rows], est["skip"][rows], est["name"][rows]                 # decided once per epoch, joined by (doc, word)
        kn = torch.tensor(KNOWN, device=self.device)
        pw = lw.softmax(1)
        if cfg.ssl == "simmatch":
            bank, by = est["bank"], est["bank_y"]; t = 0.1
            nz = lambda a: F.normalize(a, dim=1)
            qw = (nz(zw) @ bank.T / t).softmax(1); qs = (nz(zs) @ bank.T / t).log_softmax(1)
            agg = torch.zeros_like(pw).index_add_(1, by, qw)
            p = 0.9 * pw + 0.1 * agg
            conf, pl = p[:, kn].max(1); pl = kn[pl]
            pseudo = torch.where(y >= 0, -1, torch.where(unk, name, pl))
            acc = (pseudo >= 0) & (unk | (conf >= cfg.tau))
            Lu = (F.cross_entropy(ls, pseudo.clamp_min(0), reduction="none") * acc).sum() / (pseudo >= 0).sum().clamp_min(1)
            qt = qw * pw[:, by]; qt = qt / qt.sum(1, keepdim=True).clamp_min(1e-12)
            Lin = -(qt * qs).sum(1)[y < 0].mean()
            rec.update(un=Lu.item(), mul=Lin.item()); info = dict(accepted=acc, thr_u=0.0, U=0.0)
            return L + Lu + Lin, rec, dict(pseudo=pseudo, info=info, G=None)
        # weak-view argmax over all classes; a word is unknown when PPE or the model itself says so, undecided words are skipped
        unk = unk | torch.isin(lw.argmax(1), torch.tensor(UNKNOWN, device=self.device))
        pseudo = torch.where(y >= 0, -1, torch.where(unk, name, torch.where(skip, -1, kn[lw[:, kn].argmax(1)])))
        Lu, info = unsup_loss(ls, pseudo, unk, cfg, torch.tensor(est["post"], dtype=torch.float32, device=self.device)[rows]); L = L + Lu; rec.update(un=Lu.item())
        G, u = None, torch.where(pseudo >= 0)[0]
        if cfg.graph != "none":
            Lm, parts, G = sr.sr_loss(zw[u], zs[u], pw[u], ls[u].softmax(1), pseudo[u], est["protos"], self.model, cfg)
            L = L + cfg.beta * Lm; rec.update(mul=Lm.item(), rep=parts["rep"], cls=parts["cls"])
        return L, rec, dict(pseudo=pseudo, info=info, G=G, u=u)

    # ------------------------------------------------------------ one epoch
    def train_epoch(self):
        cfg, ep = self.cfg, self.epoch
        est = self.estimate(ep, self.post) if cfg.ssl != "none" and ep >= cfg.warmup_epochs else None
        if est is not None: self.post = est["post"]
        order = list(self.split["train"]); rng_for(cfg.seed, "order", ep).shuffle(order)
        self.model.train(); self.opt.zero_grad(set_to_none=True)
        agg, diag, t0 = defaultdict(list), Diagnostics(), time.time()
        for b in range(self.batches):
            it = self.items(order[b * cfg.batch_docs:(b + 1) * cfg.batch_docs])
            loss, rec, aux = self.losses(it, ep, est)
            assert torch.isfinite(loss), f"non-finite loss at epoch {ep}: {rec}"
            self.scaler.scale(loss / cfg.accum).backward()
            if (b + 1) % cfg.accum == 0 or b + 1 == self.batches:
                self.scaler.unscale_(self.opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                before = self.scaler.get_scale(); self.scaler.step(self.opt); self.scaler.update()
                if self.scaler.get_scale() >= before: self.sched.step()   # AMP skipped the step: keep the LR in step with it
                self.opt.zero_grad(set_to_none=True)
            for k, v in rec.items(): agg[k].append(v)
            if aux is not None: diag.add(it, aux)
        self.epoch += 1
        r = dict(epoch=self.epoch, lr=self.opt.param_groups[0]["lr"], sec=time.time() - t0,
                 **{k: float(np.mean(v)) for k, v in agg.items()})
        if est is not None: r["diag"] = diag.summary(); r["est"] = est["info"]
        return r

    # ------------------------------------------------------------ checkpoints
    def paths(self): return f"{self.out}/{self.cfg.tag}_latest.pt", f"{self.out}/{self.cfg.tag}_best.pt", f"{self.out}/{self.cfg.tag}.json"

    def save_latest(self):
        atomic_save(dict(hash=self.cfg.hash(), cfg=dataclasses.asdict(self.cfg), epoch=self.epoch, best=self.best, hist=self.hist, post=self.post,
                         model=self.model.state_dict(), opt=self.opt.state_dict(), sched=self.sched.state_dict(),
                         scaler=self.scaler.state_dict(), rng=(torch.get_rng_state(), torch.cuda.get_rng_state_all(),
                         np.random.get_state(), random.getstate())), self.paths()[0])

    def save_weights(self, path, extra):
        sd = {k: v.half() if v.is_floating_point() else v for k, v in self.model.state_dict().items()}
        atomic_save(dict(hash=self.cfg.hash(), cfg=dataclasses.asdict(self.cfg), epoch=self.epoch, model=sd, **extra), path)

    def resume(self):
        p = self.paths()[0]
        if not os.path.exists(p): return False
        s = torch.load(p, map_location="cpu", weights_only=False)       # only files written by this code: hash checked next
        if s["hash"] != self.cfg.hash(): raise RuntimeError(f"{p} was made with a different config; refusing to resume")
        self.model.load_state_dict(s["model"]); self.opt.load_state_dict(s["opt"]); self.sched.load_state_dict(s["sched"])
        self.scaler.load_state_dict(s["scaler"]); self.epoch, self.best, self.hist, self.post = s["epoch"], s["best"], s["hist"], s["post"]
        torch.set_rng_state(s["rng"][0]); np.random.set_state(s["rng"][2]); random.setstate(s["rng"][3])
        if self.device.type == "cuda" and len(s["rng"][1]) == torch.cuda.device_count(): torch.cuda.set_rng_state_all(s["rng"][1])
        self.log(f"[{self.cfg.tag}] resumed after epoch {self.epoch}")
        return True

    # ------------------------------------------------------------ full run
    def evaluate_test(self):
        gold = [d.gold for d in self.docs["test"]]; pred = self.predict(self.docs["test"])
        return dict(entity=entity_scores(gold, pred), token=token_scores(gold, pred),
                    entity_hungarian_EVAL_ONLY=hungarian_scores(gold, pred)), pred

    def fit(self, deadline=None):
        latest, best, js = self.paths(); cfg = self.cfg
        if os.path.exists(js) and json.load(open(js)).get("done") and json.load(open(js))["hash"] == cfg.hash():
            self.log(f"[{cfg.tag}] already finished"); return json.load(open(js))
        self.resume()
        dev = [self.docs["train"][d] for d in self.split["dev"]]
        while self.epoch < cfg.epochs:
            if deadline and time.time() > deadline:
                self.log(f"[{cfg.tag}] time limit: stopped cleanly after epoch {self.epoch}"); return dict(done=False)
            r = self.train_epoch()
            if self.epoch % cfg.eval_every == 0 or self.epoch == cfg.epochs:
                r["dev_known"] = dev_known_score([d.gold for d in dev], self.predict(dev))
                if self.epoch >= min(cfg.select_from, cfg.epochs) and r["dev_known"] > self.best:
                    self.best = r["dev_known"]; self.save_weights(best, dict(dev_known=self.best))
            self.hist.append(r); self.log(format_row(cfg, r)); self.save_latest()
        last, _ = self.evaluate_test()
        s = torch.load(best, map_location="cpu", weights_only=False); assert s["hash"] == cfg.hash()
        self.model.load_state_dict(s["model"]); self.model.float()
        res, pred = self.evaluate_test()
        out = dict(done=True, hash=cfg.hash(), cfg=dataclasses.asdict(cfg), best_epoch=s["epoch"], dev_known=s["dev_known"],
                   test_best=res, test_last=last, pred=pred, hist=self.hist)
        atomic_json(out, js); os.remove(latest)
        if cfg.run not in KEEP_WEIGHTS: os.remove(best)                  # stay inside Kaggle's 20 GB; scores are in the json
        e = res["entity"]; self.log(f"[{cfg.tag}] TEST entity F1  Known {e['Known']['f1']:.2f}  Unknown {e['Unknown']['f1']:.2f}  All {e['All']['f1']:.2f}  (best epoch {s['epoch']})")
        return out




class Diagnostics:
    """DIAGNOSTIC ONLY. Reads training gold labels to grade pseudo-labels; nothing here flows back into training."""
    def __init__(self): self.n = np.zeros((C, 5)); self.edges, self.thr, self.unk_acc = defaultdict(list), [], [0, 0]
    def add(self, it, aux):
        g = np.concatenate([x.gold for _, x in it]); p = aux["pseudo"].cpu().numpy(); a = aux["info"]["accepted"].cpu().numpy()
        u = p >= 0
        for c in range(C):
            self.n[c] += [(p == c).sum(), (a & (p == c)).sum(), (a & (p == c) & (g == c)).sum(), (u & (g == c)).sum(), (u & (p == c) & (g == c)).sum()]
        self.thr.append(aux["info"]["thr_u"])
        if aux.get("G"):
            for k, v in sr.edge_stats(aux["G"], torch.tensor(g, device=aux["u"].device)[aux["u"]]).items(): self.edges[k].append(v)
    def summary(self):
        n = self.n
        return dict(per_class={l: dict(pseudo=int(n[c, 0]), accepted=int(n[c, 1]), precision=float(n[c, 2] / max(n[c, 1], 1)),
                                       recall=float(n[c, 2] / max(n[c, 3], 1))) for c, l in enumerate(LABELS)},
                    thr_unknown=float(np.mean(self.thr)),
                    edges={k: dict(count=float(np.mean([a for a, _ in v])), same_class=float(np.nanmean([b for _, b in v]))) for k, v in self.edges.items()})


def format_row(cfg, r):
    s = f"[{cfg.tag}] ep {r['epoch']:3d}/{cfg.epochs} lr {r['lr']:.1e} {r['sec']:.0f}s " + " ".join(f"{k} {r[k]:.3f}" for k in ("sup", "un", "mul") if k in r)
    if "dev_known" in r: s += f" | dev known F1 {r['dev_known']:.2f}"
    if "diag" in r:
        d = r["diag"]["per_class"]
        s += " | header P/R (diag) " + " ".join(f"{d[l]['precision']:.2f}/{d[l]['recall']:.2f}" for l in ("B-HEADER", "I-HEADER"))
    return s
