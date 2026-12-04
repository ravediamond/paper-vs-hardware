"""Shared metrics for the offline sprint (WS-243..256). Statistics as the rig does it: episode-level bootstrap,
2,000 resamples, seed 0. auroc is imported from scripts/ws116_analyze.py (not rewritten); the rest is new.
"""
import sys
from math import comb, sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ws116_analyze import auroc as _auroc  # noqa: E402

B, SEED = 2000, 0


def auroc(neg, pos):
    """P(score_pos > score_neg), ties half. neg/pos: arrays of scores (pos = the class that should score higher)."""
    return _auroc(np.asarray(neg, float), np.asarray(pos, float))


def _boot_idx(n, rng):
    return rng.integers(0, n, n)


def auroc_ci(y, s, groups=None, b=B, seed=SEED):
    """AUROC with percentile CI. y: 1 = positive. groups: episode id per row; resamples whole groups (default: rows)."""
    y, s = np.asarray(y), np.asarray(s, float)
    g = np.arange(len(y)) if groups is None else np.asarray(groups)
    ids = np.unique(g)
    members = {i: np.where(g == i)[0] for i in ids}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(b):
        idx = np.concatenate([members[i] for i in ids[_boot_idx(len(ids), rng)]])
        yy, ss = y[idx], s[idx]
        if yy.min() == yy.max():
            continue
        out.append(_auroc(ss[yy == 0], ss[yy == 1]))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return auroc(s[y == 0], s[y == 1]), float(lo), float(hi)


def balanced_accuracy(y, pred):
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    return float((pred[y].mean() + (~pred[~y]).mean()) / 2)


def mcnemar_exact(correct_a, correct_b):
    """Two-sided exact McNemar on paired correctness vectors. Returns (b, c, p)."""
    a, bb = np.asarray(correct_a).astype(bool), np.asarray(correct_b).astype(bool)
    b, c = int((a & ~bb).sum()), int((~a & bb).sum())
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)
    return b, c, p


def _rank(x):
    x = np.asarray(x, float)
    order = x.argsort(kind="mergesort")
    r = np.empty(len(x))
    sx = x[order]
    _, inv, cnt = np.unique(sx, return_inverse=True, return_counts=True)
    r[order] = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return r


def spearman(x, y):
    rx, ry = _rank(x), _rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def spearman_ci(x, y, b=B, seed=SEED):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(b):
        i = _boot_idx(len(x), rng)
        r = spearman(x[i], y[i])
        if not np.isnan(r):
            out.append(r)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return spearman(x, y), float(lo), float(hi)


def voc(progress):
    """Value-order correlation: Spearman between a progress trace and frame order (TOPReward's VOC)."""
    p = np.asarray(progress, float)
    return spearman(p, np.arange(len(p)))


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def paired_bootstrap(a, b, stat, b_n=B, seed=SEED):
    """CI of stat(a[i]) - stat(b[i]) over the same resampled indices. a, b: arrays of equal length."""
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(b_n):
        i = _boot_idx(len(a), rng)
        v = stat(a[i]) - stat(b[i])
        if not np.isnan(v):
            d.append(v)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return stat(a) - stat(b), float(lo), float(hi)
