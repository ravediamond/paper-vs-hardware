"""WS-250 H1: partial Spearman(entropy, L1 error | horizon index), episode-level percentile bootstrap (PROTOCOL.md 7b: 10,000 resamples, seed 0, 95 %).
  python3 -I projects/adaptive-chunking/analyze.py IN.npz OUT.json
Ranks use average ranks for ties. Partial form: rank-transform entropy, error, horizon index; residualise the first two on rank(h) (OLS with
intercept); Pearson of the residuals (equals (r_xy - r_xh r_yh)/sqrt((1-r_xh^2)(1-r_yh^2))).
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import _rank  # noqa: E402

B, SEED = 10000, 0


def partial_spearman(x, y, h):
    rx, ry, rh = _rank(x), _rank(y), _rank(h)
    if min(rx.std(), ry.std(), rh.std()) == 0:
        return float("nan")
    cxy, cxh, cyh = (np.corrcoef(u, v)[0, 1] for u, v in ((rx, ry), (rx, rh), (ry, rh)))
    return float((cxy - cxh * cyh) / np.sqrt((1 - cxh ** 2) * (1 - cyh ** 2)))


def partial_resid(x, y, h):
    rx, ry, rh = _rank(x), _rank(y), _rank(h)
    A = np.c_[np.ones_like(rh), rh]
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def main():
    d = np.load(sys.argv[1])
    ent, err, ok, ep = d["entropy"], d["err"], d["valid"], d["episode"]
    C, H = ent.shape
    hh = np.broadcast_to(np.arange(H), (C, H))
    cell_ep = np.broadcast_to(ep[:, None], (C, H))
    m = ok
    x, y, h, g = ent[m], err[m], hh[m], cell_ep[m]
    eps = np.unique(ep)
    # check: two computations of the partial agree (hand formula vs residualisation)
    pt, pr = partial_spearman(x, y, h), partial_resid(x, y, h)
    assert abs(pt - pr) < 1e-9, (pt, pr)
    rng = np.random.default_rng(SEED)
    idx_by = {e: np.where(g == e)[0] for e in eps}
    boots = np.empty(B)
    for b in range(B):
        pick = rng.choice(eps, size=len(eps), replace=True)
        ii = np.concatenate([idx_by[e] for e in pick])
        boots[b] = partial_spearman(x[ii], y[ii], h[ii])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    plain = lambda u, v: float(np.corrcoef(_rank(u), _rank(v))[0, 1])
    res = {"n_episodes": int(len(eps)), "n_chunks": int(C), "n_cells": int(m.sum()), "stride": int(d["stride"]), "chunk": int(H),
           "partial_spearman": pt, "ci95": [float(lo), float(hi)], "boot_nan": int(np.isnan(boots).sum()),
           "spearman_entropy_error": plain(x, y), "spearman_horizon_error": plain(h, y), "spearman_horizon_entropy": plain(h, x),
           "per_episode_partial": {str(e): partial_spearman(x[g == e], y[g == e], h[g == e]) for e in eps},
           "H1": ("pass" if (pt >= 0.3 and lo > 0) else "not proven" if lo < 0.3 < hi else "fail" if hi < 0.3 else "open (PROTOCOL 7c)"),
           "success_rate_claim": "not tested", "bootstrap": {"B": B, "seed": SEED, "unit": "episode", "kind": "95% percentile"}}
    json.dump(res, open(sys.argv[2], "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_episode_partial"}))


if __name__ == "__main__":
    main()
