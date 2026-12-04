import json
import sys
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parent / "expected"
want = json.loads((E / "analysis.json").read_text())
fails = 0


def check(name, got, ref, tol=1e-9):
    global fails
    ok = abs(got - ref) <= tol
    fails += not ok
    print(f"{'ok ' if ok else 'BAD'} {name}: {got:.6f} (expected: {ref:.6f}, tol {tol})")


def runs(model, split):
    return [json.loads((E / "runs" / f"{model}_{split}_s{k}" / "heldout_l1.json").read_text()) for k in range(3)]


def per_episode(model, split):
    o = runs(model, split)
    eps = sorted(o[0])
    l1 = np.array([[x[e]["l1"] for e in eps] for x in o]).mean(0)
    null = np.array([o[0][e]["identity_null"] for e in eps])
    return l1, null


res = {s: (*[per_episode(m, s)[0] for m in ("gawm", "nowm")], per_episode("gawm", s)[1]) for s in ("train172", "quarter_seed0")}
n_ep = len(res["train172"][0])
idx = np.random.default_rng(0).integers(0, n_ep, (2000, n_ep))
lo_hi = lambda x: np.percentile(x, [2.5, 97.5])
for s, (g, n, nl) in res.items():
    d = g - n
    ci = lo_hi(d[idx].mean(1))
    check(f"{s} GAWM-S mean L1", g.mean(), want[s]["gawm"])
    check(f"{s} w/o world model mean L1", n.mean(), want[s]["nowm"])
    check(f"{s} identity null mean L1", nl.mean(), want[s]["null"])
    check(f"{s} paired diff", d.mean(), want[s]["diff"])
    check(f"{s} CI low", ci[0], want[s]["ci"][0])
    check(f"{s} CI high", ci[1], want[s]["ci"][1])
gap = lambda s: res[s][1] - res[s][0]
gd = gap("quarter_seed0") - gap("train172")
ci = lo_hi(gd[idx].mean(1))
check("B2 gap at quarter data", gap("quarter_seed0").mean(), want["B2_gap_q"])
check("B2 gap at full data", gap("train172").mean(), want["B2_gap_full"])
check("B2 gap difference", gd.mean(), want["B2_gapdiff"])
check("B2 CI low", ci[0], want["B2_ci"][0])
check("B2 CI high", ci[1], want["B2_ci"][1])
check("episodes held out", n_ep, 10, 0)
lat = json.loads((E / "latency.json").read_text())
check("full chunk query median, ms (read, not recomputed)", lat["full_ms_median_p90_min"][0], 42.998, 0.0005)
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
