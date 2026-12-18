"""Distances between what comes out, and the small predictors of what will come out."""
import math

import numpy as np
import torch


@torch.no_grad()
def js(lm, HA, HB, chunk=32):
    """Jensen-Shannon divergence (nats, 0..ln 2) between the answers two sets of final hidden states give. [n]"""
    out = np.zeros(len(HA), np.float32)
    for s in range(0, len(HA), chunk):
        a, b = lm.logprobs(HA[s:s + chunk]), lm.logprobs(HB[s:s + chunk])
        m = torch.logsumexp(torch.stack([a, b]), 0) - math.log(2)
        out[s:s + chunk] = (0.5 * ((a.exp() * (a - m)).sum(-1) + (b.exp() * (b - m)).sum(-1))).clamp_min(0).cpu().numpy()
    return out


def cosd(A, B):
    A, B = np.asarray(A, np.float32), np.asarray(B, np.float32)
    na, nb = np.linalg.norm(A, axis=-1), np.linalg.norm(B, axis=-1)
    return 1.0 - (A * B).sum(-1) / np.maximum(na * nb, 1e-9)


def boot(x, seed=0, n=2000):
    """Mean and a 95% bootstrap interval over the first axis (e.g. over endpoints)."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(mean=None, lo=None, hi=None, n=0)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.percentile(means, 2.5)), hi=float(np.percentile(means, 97.5)),
                n=int(len(x)))


def ratio_boot(x, y, seed=0, n=2000):
    """mean(x) / mean(y) with a 95% bootstrap interval, x and y paired (same endpoints)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) == 0 or y.mean() <= 0:
        return dict(ratio=None, lo=None, hi=None)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(x), size=(n, len(x)))
    r = x[ix].mean(1) / np.maximum(y[ix].mean(1), 1e-12)
    return dict(ratio=float(x.mean() / y.mean()), lo=float(np.percentile(r, 2.5)), hi=float(np.percentile(r, 97.5)))


def spearman(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    rx, ry = x.argsort().argsort().astype(np.float64), y.argsort().argsort().astype(np.float64)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / max(np.sqrt((rx ** 2).sum() * (ry ** 2).sum()), 1e-12))


# ---------------------------------------------------------------------- predictors
def ridge(Xtr, Ytr, Xte, seed=0, val=0.15, grid=(1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 0.3, 1.0, 3.0, 10.0, 100.0)):
    """Linear ridge in its dual form (features may outnumber examples). The strength is chosen on a held-out part
    of the TRAINING journeys, then the whole training set is refitted. Returns (predictions, chosen alpha)."""
    Xtr, Ytr, Xte = (np.asarray(a, np.float64) for a in (Xtr, Ytr, Xte))
    xm, ym = Xtr.mean(0), Ytr.mean(0)
    Xtr, Xte, Ytr = Xtr - xm, Xte - xm, Ytr - ym
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(Xtr))
    nv = max(int(val * len(Xtr)), 1)
    v, f = perm[:nv], perm[nv:]

    def solve(Xf, Yf, Xq, alphas):
        K = Xf @ Xf.T
        lam, Q = np.linalg.eigh(K)
        QtY = Q.T @ Yf
        Kq = Xq @ Xf.T
        scale = max(float(np.mean(np.diag(K))), 1e-12)
        return [Kq @ (Q @ (QtY / (lam + a * scale)[:, None])) for a in alphas]

    preds = solve(Xtr[f], Ytr[f], Xtr[v], grid)
    err = [float(((p - Ytr[v]) ** 2).sum()) for p in preds]
    a = grid[int(np.argmin(err))]
    return solve(Xtr, Ytr, Xte, [a])[0] + ym, a


def nearest_copy(Ftr, Ytr, Fte):
    """Copy the target of the training journey whose features are nearest (cosine)."""
    A = Ftr / np.maximum(np.linalg.norm(Ftr, axis=1, keepdims=True), 1e-9)
    B = Fte / np.maximum(np.linalg.norm(Fte, axis=1, keepdims=True), 1e-9)
    return Ytr[np.argmax(B @ A.T, axis=1)]


def r2(Y, P, ref_mean):
    return float(1.0 - ((Y - P) ** 2).sum() / max(((Y - ref_mean) ** 2).sum(), 1e-12))
