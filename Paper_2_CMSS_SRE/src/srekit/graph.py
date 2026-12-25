"""Phase 5: Synergistic Refinement (Eqs. 8-16)."""
import math
import numpy as np, torch, torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


@torch.no_grad()
def eq8_knn(x, k):
    """Eq. 8. Symmetric k-nearest-neighbour graph (cosine), no self loops."""
    n = len(x); A = torch.zeros(n, n, dtype=torch.bool, device=x.device)
    if n < 2: return A
    s = F.normalize(x.float(), dim=1); s = s @ s.T; s.fill_diagonal_(-math.inf)
    A.scatter_(1, s.topk(min(k, n - 1), 1).indices, True)
    return A | A.T


@torch.no_grad()
def eq9_11_dthr(x, A):
    """Eqs. 9-11. H = [x x^T > 0]: row i is the hash of word i, so its length K is the number of words in the batch.
    s = mean cosine similarity between different hash rows, xi = K arccos(s) / pi. Edges of G_a with
    Hamming(h_i, h_j) > xi are removed. (Eq. 11 prints 1/B in front of a double sum; the mean over pairs is used.)"""
    n = len(x)
    if n < 2: return A, 0.0
    x = F.normalize(x.float(), dim=1); H = (x @ x.T > 0).float()
    both = H @ H.T; on = H.sum(1)
    ham = on[:, None] + on[None] - 2 * both
    cos = both / (on[:, None] * on[None]).sqrt().clamp_min(1e-12)
    s = ((cos.sum() - cos.diagonal().sum()) / (n * (n - 1))).clamp(-1, 1).item()
    xi = n * math.acos(s) / math.pi
    return A & (ham <= xi), xi


@torch.no_grad()
def eq12_13_sc(A, pseudo):
    """Eqs. 12-13. Largest connected component per pseudo-class; every pair inside one component becomes positive."""
    same = A & (pseudo[:, None] == pseudo[None])
    _, comp = connected_components(csr_matrix(same.cpu().numpy()), directed=False)
    y = pseudo.cpu().numpy(); keep = np.zeros(len(y), bool)
    for c in np.unique(y):
        i = np.where(y == c)[0]; ids, cnt = np.unique(comp[i], return_counts=True)
        keep[i[comp[i] == ids[cnt.argmax()]]] = True
    keep = torch.from_numpy(keep).to(A.device)
    G = (pseudo[:, None] == pseudo[None]) & keep[:, None] & keep[None]
    G.fill_diagonal_(False)
    return G


def refine(x, pseudo, cfg):
    """Runs the stages enabled by cfg.graph; returns the affinity graph and every intermediate graph for logging."""
    G = {"knn": eq8_knn(x, cfg.k)}; A = G["knn"]
    if cfg.graph in ("dthr", "sc"): A, _ = eq9_11_dthr(x, A); G["dthr"] = A
    if cfg.graph in ("sc", "knn_sc"): A = eq12_13_sc(A, pseudo); G["sc"] = A
    return A, G


def graph_nce(q, k, A, temp):
    """Eqs. 14-15. InfoNCE (with the minus sign): positives of row i are its own other view plus its graph neighbours."""
    lp = (F.normalize(q, dim=1) @ F.normalize(k, dim=1).T / temp).log_softmax(1)
    pos = A | torch.eye(len(q), dtype=torch.bool, device=q.device)
    return -((lp * pos).sum(1) / pos.sum(1)).mean()


def class_embedding(p_cls, z, protos):
    """p_hat = normalise(p_cls * p_s); p_s = softmax of cosine similarity to the class prototypes (ordered by class id)."""
    ps = (F.normalize(z, dim=1) @ F.normalize(protos, dim=1).T).softmax(1)
    p = p_cls * ps
    return p / p.sum(1, keepdim=True).clamp_min(1e-12)


def sr_loss(z_w, z_s, p_w, p_s, pseudo, protos, model, cfg):
    """L_mul = gamma * L_cls + (1 - gamma) * L_rep (Eq. 16). The weak view carries no gradient.
    Graphs are built on z_ws, z_sw and on both class embeddings; the losses act on the outputs of the extra heads."""
    a = cfg.alpha
    z_w = F.normalize(z_w.detach(), dim=1); z_s = F.normalize(z_s, dim=1)
    z_ws, z_sw = a * z_s + (1 - a) * z_w, a * z_w + (1 - a) * z_s
    def pair(u, v, head):
        Au, Gu = refine(u.detach(), pseudo, cfg); Av, _ = refine(v.detach(), pseudo, cfg)
        hu, hv = head(u), head(v)
        return 0.5 * (graph_nce(hu, hv, Au, cfg.nce_temp) + graph_nce(hv, hu, Av, cfg.nce_temp)), Gu
    L_rep, G = pair(z_ws, z_sw, model.proj_rep)
    if not cfg.multi_level: return L_rep, dict(rep=L_rep.item(), cls=0.0), G
    L_cls, _ = pair(class_embedding(p_s, z_s, protos), class_embedding(p_w.detach(), z_w, protos), model.proj_cls)
    return cfg.gamma * L_cls + (1 - cfg.gamma) * L_rep, dict(rep=L_rep.item(), cls=L_cls.item()), G


def edge_stats(G, gold):
    """DIAGNOSTIC ONLY: edges and share joining words of the same true class, per stage."""
    same = gold[:, None] == gold[None]
    return {k: (int(A.sum()) // 2, float(same[A].float().mean()) if A.any() else float("nan")) for k, A in G.items()}
