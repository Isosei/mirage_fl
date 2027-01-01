"""Aggregation rules. Every rule receives the current parameters, the K client updates as rows of a matrix and a context."""
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linprog
from . import model as M


@dataclass
class Panel:
    """Labelled server records with their timing views and attack families."""
    xv: torch.Tensor
    y: torch.Tensor
    family: np.ndarray

    def __len__(self):
        return len(self.y)


@dataclass
class Context:
    panel: Panel = None
    assumed_bad: int = 5      # compromised clients the server plans for; it is never told the true number
    seed: int = 0
    rnd: int = 0


def clip(D, mult=2.5):
    """Scale down every update whose norm exceeds `mult` times the median norm."""
    norms = D.norm(dim=1)
    cap = mult * norms.median() + 1e-8
    return D * torch.clamp(cap / (norms + 1e-12), max=1.0).unsqueeze(1)


def strata_losses(vec, panel, min_family=25):
    """Losses on clean benign, clean malicious and timing-manipulated malicious records, then on each family with enough records."""
    model = M.load(vec)
    model.eval()
    y, fam = panel.y, panel.family
    out, names = [], []
    with torch.no_grad():
        z_clean = model(panel.xv[0])
        z_worst = model(M.worst_view(model, panel.xv, y, tuple(range(len(M.FACTORS)))))
    def add(name, mask, z):
        if int(mask.sum()) >= 5:
            out.append(float(F.binary_cross_entropy_with_logits(z[mask], y[mask])))
            names.append(name)
    mal = y > 0.5
    add("benign", ~mal, z_clean)
    add("malicious", mal, z_clean)
    add("timing", mal, z_worst)
    for f in sorted(set(fam[mal.numpy()])):
        mask = mal & torch.as_tensor(fam == f)
        if int(mask.sum()) >= min_family:
            add("family:" + f, mask, z_worst)
    return np.asarray(out), names


def clean_loss(vec, panel):
    model = M.load(vec)
    model.eval()
    with torch.no_grad():
        return float(F.binary_cross_entropy_with_logits(model(panel.xv[0]), panel.y))


def fedavg(base, D, ctx):
    D = clip(D)
    return D.mean(0), np.full(len(D), 1 / len(D))


def krum(base, D, ctx):
    D = clip(D)
    K, f = len(D), ctx.assumed_bad
    dist = torch.cdist(D, D) ** 2
    scores = torch.sort(dist, 1).values[:, 1:K - f - 1].sum(1)
    w = np.zeros(K)
    w[int(scores.argmin())] = 1.0
    return D[int(scores.argmin())], w


def trimmed_mean(base, D, ctx):
    D = clip(D)
    K, f = len(D), ctx.assumed_bad
    return torch.sort(D, 0).values[f:K - f].mean(0), np.full(K, np.nan)   # the rule has no per-client weights


def geometric_median(base, D, ctx, iters=100, tol=1e-7):
    D = clip(D)
    z = D.mean(0)
    for _ in range(iters):
        w = 1.0 / torch.clamp((D - z).norm(dim=1), min=1e-8)
        new = (w.unsqueeze(1) * D).sum(0) / w.sum()
        if (new - z).norm() < tol:
            z = new
            break
        z = new
    w = 1.0 / torch.clamp((D - z).norm(dim=1), min=1e-8)
    return z, (w / w.sum()).numpy()


def fltrust(base, D, ctx):
    """Cosine trust against an update trained on the panel, with every client update rescaled to the server norm."""
    p = ctx.panel
    steps = 8
    ref = M.local_train(base, p.xv, p.y, ctx.seed + 1000 + ctx.rnd, steps_cap=steps, epochs=steps)
    rn = ref.norm() + 1e-12
    norms = D.norm(dim=1) + 1e-12
    trust = torch.clamp((D @ ref) / (norms * rn), min=0.0)
    if float(trust.sum()) <= 1e-12:
        return ref, np.zeros(len(D))
    w = trust / trust.sum()
    return (w.unsqueeze(1) * D * (rn / norms).unsqueeze(1)).sum(0), w.numpy()


def lfr(base, D, ctx):
    """Loss function based rejection: drop the updates whose removal lowers the panel loss of the mean the most."""
    D = clip(D)
    K, f = len(D), ctx.assumed_bad
    total = D.sum(0)
    full = clean_loss(base + total / K, ctx.panel)
    impact = np.array([full - clean_loss(base + (total - D[i]) / (K - 1), ctx.panel) for i in range(K)])
    keep = np.argsort(impact)[:K - f]
    w = np.zeros(K)
    w[keep] = 1 / len(keep)
    return D[keep].mean(0), w


def zeno(base, D, ctx, rho=5e-4):
    """Keep the updates with the best loss decrease on the panel, penalised by their squared norm."""
    D = clip(D)
    K, f = len(D), ctx.assumed_bad
    l0 = clean_loss(base, ctx.panel)
    score = np.array([l0 - clean_loss(base + D[i], ctx.panel) - rho * float(D[i].norm() ** 2) for i in range(K)])
    keep = np.argsort(-score)[:K - f]
    w = np.zeros(K)
    w[keep] = 1 / len(keep)
    return D[keep].mean(0), w


def _label_losses(vec, panel, min_family=25):
    model = M.load(vec)
    model.eval()
    y, fam = panel.y, panel.family
    with torch.no_grad():
        per = F.binary_cross_entropy_with_logits(model(panel.xv[0]), y, reduction="none")
    out = [float(per[y < 0.5].mean())] if int((y < 0.5).sum()) >= 5 else []
    mal = y > 0.5
    fams = [f for f in sorted(set(fam[mal.numpy()])) if int((mal & torch.as_tensor(fam == f)).sum()) >= min_family]
    if fams:
        out += [float(per[mal & torch.as_tensor(fam == f)].mean()) for f in fams]
    elif int(mal.sum()) >= 5:
        out.append(float(per[mal].mean()))
    return np.asarray(out + [float(per.mean())])


def fedval(base, D, ctx, s1=3.0, s2=3.0, s1_avg=5.0, C=3.0):
    """FedVal score of Valadi et al.: per-label loss gain over the average client loss, with poorly served labels weighted up.

    The labels are the benign class and every attack family with at least 25 panel records, or the malicious class
    as a whole when no family reaches that count; the last entry is the loss on the whole panel.
    """
    D = clip(D)
    K = len(D)
    L = np.stack([_label_losses(base + D[i], ctx.panel) for i in range(K)])
    g = L.mean(0)   # reference losses are the means over the client models, as in the published score
    mad = np.abs(L - g).mean(0) + 1e-12
    div = (g - L) / mad
    boost = np.maximum(1.0, (g[:-1] / max(g[-1], 1e-12)) ** s2)
    score = (boost * s1 * div[:, :-1] + C * s1).sum(1) + s1_avg * div[:, -1] + C * s1_avg
    score = np.maximum(score, 0.0)
    w = score / score.sum() if score.sum() > 0 else np.full(K, 1 / K)
    return (torch.tensor(w, dtype=D.dtype).unsqueeze(1) * D).sum(0), w


def score_average(base, D, ctx, temp=10.0):
    """Counterfactual scoring without the minimax step: soft-min weights on the mean stratum loss."""
    D = clip(D)
    loss = np.array([strata_losses(base + d, ctx.panel)[0].mean() for d in D])
    w = np.exp(-temp * (loss - loss.min()))
    w /= w.sum()
    return (torch.tensor(w, dtype=D.dtype).unsqueeze(1) * D).sum(0), w


def minimax_weights(L, cap, shrink):
    """Solve min_w max_g sum_k w_k L[k, g] over the capped simplex, then shrink towards uniform weights."""
    K, G = L.shape
    c = np.r_[np.zeros(K), 1.0]
    A = np.c_[L.T, -np.ones(G)]
    res = linprog(c, A_ub=A, b_ub=np.zeros(G), A_eq=np.r_[np.ones(K), 0.0][None], b_eq=[1.0],
                  bounds=[(0.0, cap)] * K + [(None, None)], method="highs")
    w = np.maximum(res.x[:K], 0) if res.success else np.full(K, 1 / K)
    w = w / w.sum()
    return (1 - shrink) / K + shrink * w


def minimax(base, D, ctx, shrink=0.85, cap=None):
    """Counterfactual minimax aggregation (the MIRAGE-FL rule)."""
    D = clip(D)
    K = len(D)
    L = np.stack([strata_losses(base + d, ctx.panel)[0] for d in D])
    w = minimax_weights(L, max(0.08, 1.8 / K) if cap is None else cap, shrink)
    return (torch.tensor(w, dtype=D.dtype).unsqueeze(1) * D).sum(0), w


def minimax_no_shrink(base, D, ctx):
    """Ablation: the capped program without shrinkage towards uniform weights."""
    return minimax(base, D, ctx, shrink=1.0)


def minimax_free(base, D, ctx):
    """Ablation: the program with neither cap nor shrinkage."""
    return minimax(base, D, ctx, shrink=1.0, cap=1.0)


RULES = {"FedAvg": fedavg, "Krum": krum, "TrimmedMean": trimmed_mean, "GeoMedian": geometric_median, "FLTrust": fltrust,
         "LFR": lfr, "Zeno": zeno, "FedVal": fedval, "ScoreAvg": score_average, "Minimax": minimax,
         "MinimaxNoShrink": minimax_no_shrink, "MinimaxFree": minimax_free}
PANEL_RULES = ("FLTrust", "LFR", "Zeno", "FedVal", "ScoreAvg", "Minimax")
