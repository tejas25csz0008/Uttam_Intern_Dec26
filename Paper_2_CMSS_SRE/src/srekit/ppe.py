"""Phase 4: Progressive Prototype Estimation (Eqs. 1-7)."""
import numpy as np, torch, torch.nn.functional as F
from .config import *


def eq1_prototypes(feat, y, global_rep=None):
    """Eq. 1. Labeled features -> one prototype per known class, weighted by cosine similarity to the global class
    representation. A class with no labeled word in the batch keeps its global representation."""
    out = []
    for i, c in enumerate(KNOWN):
        f = feat[y == c]
        g = global_rep[i] if global_rep is not None else f.mean(0)
        if len(f) == 0: out.append(g); continue
        w = F.cosine_similarity(f, g[None], dim=1).clamp_min(1e-6)
        out.append((w[:, None] * f).sum(0) / w.sum())
    return torch.stack(out)


def eq3_threshold(mean_known, mean_unknown, cfg):
    """Eq. 3. Printed form gives a negative U, so |log| is used and the threshold is clipped to [0, tau] (ASSUMPTION A7)."""
    U = mean_known / (abs(float(np.log(max(mean_unknown, 1e-12)))) + cfg.nu)
    return min(max(cfg.tau - U, 0.0), cfg.tau), U


def eq45_adjustment(p_strong, accepted, cfg):
    """Eqs. 4-5. w = log of the normalised mean prediction over accepted words (detached)."""
    q = p_strong[accepted].mean(0).clamp_min(cfg.nu)
    return torch.log(q / q.sum()).detach()


def eq67_reliability(p, cfg):
    """Eqs. 6-7. r = 1 / (nu + T (1 - p + R)), detached."""
    return (1.0 / (cfg.nu + cfg.T * (1.0 - p + cfg.R))).detach()


def unsup_loss(logits_s, pseudo, unk_like, cfg, post=None):
    """L_un. Pseudo-labels come from the weak view, confidence and gradients from the strong view."""
    p = logits_s.softmax(-1); conf = p.max(-1).values.detach()
    # A pseudo-label given by PPE carries PPE's own posterior as confidence; the classifier did not make that decision (A20)
    if post is not None: conf = torch.where(post > cfg.unk_post, torch.maximum(conf, post), conf)
    has = pseudo >= 0
    kn, un = has & ~unk_like, has & unk_like
    if un.any() and kn.any(): thr_u, U = eq3_threshold(conf[kn].mean().item(), conf[un].mean().item(), cfg)
    else: thr_u, U = cfg.tau, 0.0
    acc = has & (conf >= torch.where(unk_like, thr_u, cfg.tau))
    info = dict(thr_u=thr_u, U=U, accepted=acc)
    if not acc.any(): return logits_s.sum() * 0.0, info
    w = eq45_adjustment(p.detach(), acc, cfg) if cfg.logit_adjust else 0.0
    ce = F.cross_entropy((logits_s + w)[acc], pseudo[acc], reduction="none")
    if cfg.reliability: ce = ce * eq67_reliability(p.detach()[acc].gather(1, pseudo[acc][:, None])[:, 0], cfg)
    # Eq. 7 sums over ACCEPTED words. Their mean is used, so the loss scale does not depend on the page length.
    return ce.mean(), info


def run_starts(boxes):
    """True where a word opens a new layout block, i.e. its box differs from the previous word's box. Uses input only."""
    return np.array([i == 0 or boxes[i] != boxes[i - 1] for i in range(len(boxes))])


# ---------------------------------------------------------------- known / unknown separation, once per epoch, no gold labels
def _gmm2(x, seed):
    """Two-component GMM on a 1-D score; returns the posterior of the higher component, monotone at the low end."""
    from sklearn.mixture import GaussianMixture
    G = GaussianMixture(2, random_state=seed, n_init=5, reg_covar=1e-5).fit(x[:, None]); hi = int(G.means_[:, 0].argmax())
    return lambda v: G.predict_proba(v[:, None])[:, hi] * (v > G.means_[:, 0].min())


def label_density_score(mid, y, block, page, seed):
    """ASSUMPTION A5. 5 % of every known class is labeled and 0 % of the unknown classes, so a region of feature space
    without labeled words is probably unknown. Words are pooled over their layout block (words sharing one box), then a
    page-cross-fitted logistic regression separates labeled from unlabeled words. High score = looks never-labeled."""
    import inspect
    from sklearn.linear_model import LogisticRegression
    reg = dict(alpha=1e4) if "alpha" in inspect.signature(LogisticRegression).parameters else dict(C=1e-4)   # same strength; C is being removed
    S = block.max() + 1; n = np.bincount(block, minlength=S); lab = np.bincount(block, y >= 0, minlength=S)
    M = np.zeros((S, mid.shape[1]), np.float64); np.add.at(M, block, mid); M /= n[:, None]
    M = (M - M.mean(0)) / (M.std(0) + 1e-6)
    val, vec = np.linalg.eigh(M.T @ M / S); Q = M @ vec[:, ::-1][:, :100]; Q /= Q.std(0) + 1e-6
    pages = np.unique(page); fold = np.zeros(S, int); fold[block] = np.searchsorted(pages, page) % 5
    a0 = (n - lab).sum() / max(lab.sum(), 1); s = np.zeros(S)
    for k in range(5):
        a = fold != k
        if a.all() or not a.any(): continue
        m = LogisticRegression(max_iter=300, **reg).fit(np.r_[Q[a], Q[a]], np.r_[np.ones(a.sum()), np.zeros(a.sum())],
                                                         sample_weight=np.r_[lab[a] * a0, (n - lab)[a]])
        s[~a] = -m.decision_function(Q[~a])
    return s[block], lab[block] == 0


def estimate_sre(e, cfg, post=None):
    """Eqs. 1-2: prototypes, distances, unknown posterior. `post` is computed at the first SSL epoch and then reused."""
    Z, y, dev = e["z"], e["y"], e["z"].device; yt = torch.tensor(y, device=dev); un = y < 0
    g = torch.stack([Z[yt == c].mean(0) for c in KNOWN])                         # global representation z_k
    acc, cnt, i = torch.zeros_like(g), torch.zeros(len(KNOWN), device=dev), 0
    for n in e["sizes"]:                                                         # Eq. 1 on every batch, then averaged
        q = eq1_prototypes(Z[i:i + n], yt[i:i + n], g); k = torch.stack([(yt[i:i + n] == c).sum() for c in KNOWN]).float()
        acc += q * k[:, None]; cnt += k; i += n
    q = acc / cnt[:, None]
    d = torch.cdist(Z, q).cpu().numpy()                                          # PDM, Euclidean
    if post is None:
        if cfg.unk_rule == "distance": s, free = d.min(1), un                    # Eq. 2 taken literally: far component = unknown
        else: s, free = label_density_score(e["mid"].cpu().numpy(), y, e["block"], e["page"], cfg.seed)
        post = _gmm2(s[un], cfg.seed)(s) * free * un
    unk, mid = post > cfg.unk_post, (post > 0.5) & (post <= cfg.unk_post)
    start = e["start"]; name = torch.tensor(np.where(start, B_UNK, I_UNK), device=dev)
    mu = e["pw"].argmax(1).cpu().numpy(); members = (unk | np.isin(mu, UNKNOWN)) & un
    P = torch.empty(C, Z.shape[1], device=dev); P[KNOWN] = q
    for c, sel in ((B_UNK, members & start), (I_UNK, members & ~start)):
        P[c] = Z[torch.tensor(sel, device=dev)].mean(0) if sel.any() else Z[torch.tensor(un, device=dev)].mean(0)
    return dict(unk=torch.tensor(unk, device=dev), skip=torch.tensor(mid, device=dev), name=name, protos=P, post=post, dist=d,
                info=dict(unk_like=int(unk.sum()), undecided=int(mid.sum()), known_like=int((un & ~unk & ~mid).sum())))


def estimate_simmatch(e, cfg, post=None):
    """B2. Out-of-distribution words = low-confidence GMM component; K-means splits them into |C_U| = 2 classes.
    The cluster that more often opens a layout block is called B-HEADER."""
    from sklearn.cluster import KMeans
    Z, y = F.normalize(e["z"], dim=1), e["y"]; un = y < 0; dev = Z.device
    s = 1 - e["pw"][:, KNOWN].max(1).values.cpu().numpy(); ood = (_gmm2(s[un], cfg.seed)(s) > 0.5) & un
    name = np.full(len(y), B_UNK)
    if ood.sum() >= 2:
        a = KMeans(2, n_init=5, random_state=cfg.seed).fit(Z[torch.tensor(ood, device=dev)].cpu().numpy()).labels_
        fr = [e["start"][ood][a == k].mean() if (a == k).any() else 0 for k in (0, 1)]; name[ood] = np.where(a == int(np.argmax(fr)), B_UNK, I_UNK)
    lb = torch.tensor(~un, device=dev)
    return dict(unk=torch.tensor(ood, device=dev), skip=torch.zeros(len(y), dtype=torch.bool, device=dev), name=torch.tensor(name, device=dev),
                bank=Z[lb], bank_y=torch.tensor(y[~un], device=dev), post=None, info=dict(unk_like=int(ood.sum()), undecided=0, known_like=int((un & ~ood).sum())))


ESTIMATORS = {"sre": estimate_sre, "simmatch": estimate_simmatch}
