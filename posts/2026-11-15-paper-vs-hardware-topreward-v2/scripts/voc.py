#!/usr/bin/env python3
"""F1: VOC of TOPReward (paper Eq.1,2,4) on own successes from saved per-prefix scores.
python3 voc.py --scores own.jsonl --labels rollout_labels.csv --out results/voc_8b.json  (rows stored in out)"""
import argparse, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ap = argparse.ArgumentParser(); ap.add_argument("--scores"); ap.add_argument("--labels"); ap.add_argument("--out")
a = ap.parse_args()
d = pd.DataFrame([json.loads(l) for l in open(a.scores)])
lab = pd.read_csv(a.labels)[["episode_index", "outcome"]]
d = d.merge(lab, on="episode_index"); d = d[d.outcome == "success"]
rows = []
for _, r in d.iterrows():
    x = np.array(r.r_true, float); s = (x - x.min()) / (x.max() - x.min() + 1e-6)
    v = spearmanr(np.arange(len(s)), s).statistic
    rows.append({"episode_index": int(r.episode_index), "voc": None if np.isnan(v) else float(v), "K": len(s)})
v = np.array([r["voc"] for r in rows if r["voc"] is not None]); rng = np.random.default_rng(0)
bm = [rng.choice(v, len(v)).mean() for _ in range(2000)]; bd = [np.median(rng.choice(v, len(v))) for _ in range(2000)]
out = {"n_success": len(rows), "n_valid": len(v), "voc_mean": v.mean(), "voc_mean_ci95": list(np.percentile(bm, [2.5, 97.5])),
       "voc_median": float(np.median(v)), "voc_median_ci95": list(np.percentile(bd, [2.5, 97.5])),
       "ramp_baseline_voc": 1.0, "rows": rows}
json.dump(out, open(a.out, "w"), indent=1, default=float)
print({k: out[k] for k in out if k != "rows"})
