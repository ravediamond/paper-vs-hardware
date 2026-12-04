import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from metrics import wilson

HERE = Path(__file__).resolve().parent
rows_file = json.loads((HERE / "data" / "curewm_rows.json").read_text())
want = json.loads((HERE / "expected" / "summary.json").read_text())
rows = rows_file["rows"]
fails = 0


def check(name, got, ref, tol=1e-12):
    global fails
    ok = abs(got - ref) <= tol
    fails += not ok
    print(f"{'ok ' if ok else 'BAD'} {name}: {got:.6f} (want {ref:.6f}, tol {tol})")


thr = float(np.median(rows_file["nn_success"]))
check("matching threshold (median nearest-neighbour distance of the 44 successes)", thr, want["threshold"])
check("threshold, RESULT text 7.469", thr, 7.469, 0.0005)
fe = sorted({r["f"] for r in rows})
check("failures matched with anchors", len(fe), want["n_matched_with_anchors"], 0)
check("failures unmatched", len(rows_file["unmatched"]), want["n_unmatched"], 0)
check("anchor predictions scored", len(rows), want["n_anchor_preds"], 0)
check("failures in total (matched + unmatched)", len(fe) + len(rows_file["unmatched"]), want["n_failures"], 0)
rng = np.random.default_rng(0)
for nm in ("wm", "copy"):
    opt = {e: [r[nm + "_toS"] < r[nm + "_toF"] for r in rows if r["f"] == e] for e in fe}
    epc = np.array([np.mean(v) > 0.5 for v in opt.values()])
    frac = np.array([np.mean(v) for v in opt.values()])
    k = int(epc.sum())
    lo, hi = wilson(k, len(fe))
    pool = np.array([x for v in opt.values() for x in v])
    bs = [np.mean(frac[rng.integers(0, len(fe), len(fe))]) for _ in range(2000)]
    w = want[nm]
    check(f"{nm}: failures called optimistic (k)", k, w["k"], 0)
    check(f"{nm}: Wilson low", lo, w["wilson"][0], 1e-9)
    check(f"{nm}: Wilson high", hi, w["wilson"][1], 1e-12)
    check(f"{nm}: anchor-level optimism rate", float(pool.mean()), w["anchor_rate"])
    check(f"{nm}: mean per-failure optimistic share", float(frac.mean()), w["mean_ep_frac"])
    check(f"{nm}: bootstrap low", float(np.percentile(bs, 2.5)), w["boot_ci_mean_ep_frac"][0])
    check(f"{nm}: bootstrap high", float(np.percentile(bs, 97.5)), w["boot_ci_mean_ep_frac"][1])
check("J1: optimism rate of the world model under 50 % (1 = yes, bar fails)", float(want["wm"]["ep_rate"] < 0.5), 1, 0)
print("distances in data/curewm_rows.json are read, not recomputed: they need the W1 latents of the 69 rollouts")
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
