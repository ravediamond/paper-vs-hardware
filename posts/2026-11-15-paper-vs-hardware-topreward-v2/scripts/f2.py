#!/usr/bin/env python3
"""F2/F3 (WS-248): AUROC success vs failure on the 69 own rollouts for Qwen3-VL-4B (bf16) vs the saved 8B scores, VOC of the 4B
on successes, elapsed-time (-length) baseline. Same code path as journal/papers/failure-monitors/topreward/topreward_analysis.py.
python3 f2.py --s4 own_4b.jsonl --s8 own.jsonl --labels rollout_labels.csv --out results/f2.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from topreward_analysis import scores, z, boot1, auroc  # noqa
ap = argparse.ArgumentParser(); [ap.add_argument(k) for k in ("--s4", "--s8", "--labels", "--out")]; a = ap.parse_args()
lab = pd.read_csv(a.labels)[["episode_index", "policy", "outcome"]]
def prep(p):
    d, nerr = scores(p); d = d.merge(lab, on="episode_index"); d = d[d.outcome.isin(["success", "failure"])].copy()
    d["y"] = d.outcome == "success"; d["s_succ"] = z(d.s_top) + z(d.s_yn); d["neg_len"] = -d.length.astype(float)
    return d, nerr
d4, e4 = prep(a.s4); d8, e8 = prep(a.s8)
common = sorted(set(d4.episode_index) & set(d8.episode_index))
d4 = d4[d4.episode_index.isin(common)].copy(); d8 = d8[d8.episode_index.isin(common)].copy()
d4["s_succ"] = z(d4.s_top) + z(d4.s_yn); d8["s_succ"] = z(d8.s_top) + z(d8.s_yn)  # z within the common set, both models
out = {"n": len(common), "n_success": int(d4.y.sum()), "errors_4b": e4, "errors_8b": e8}
for name, d in (("4b", d4), ("8b", d8)):
    out[name] = {s: {"auroc": auroc(d.y, d[s]), "ci95": boot1(d, lambda x, s=s: auroc(x.y, x[s]), "outcome")} for s in ("s_succ", "s_top", "s_yn")}
out["elapsed"] = {"auroc": auroc(d4.y, d4.neg_len), "ci95": boot1(d4, lambda x: auroc(x.y, x.neg_len), "outcome")}
out["delta_4b_minus_8b"] = out["4b"]["s_succ"]["auroc"] - out["8b"]["s_succ"]["auroc"]
rng = np.random.default_rng(0); m = d4.merge(d8[["episode_index", "s_succ"]], on="episode_index", suffixes=("4", "8")); db = []
for _ in range(2000):
    s = m.iloc[rng.integers(0, len(m), len(m))]
    if s.y.nunique() == 2: db.append(auroc(s.y, s.s_succ4) - auroc(s.y, s.s_succ8))
out["delta_ci95_paired_bootstrap"] = list(np.percentile(db, [2.5, 97.5]))
v = []
for _, r in d4[d4.y].iterrows():
    x = np.array(r.r_true, float); s = (x - x.min()) / (x.max() - x.min() + 1e-6); v.append(spearmanr(np.arange(len(s)), s).statistic)
v = np.array(v); v = v[~np.isnan(v)]; bm = [rng.choice(v, len(v)).mean() for _ in range(2000)]
out["voc_4b"] = {"n": len(v), "mean": v.mean(), "ci95": list(np.percentile(bm, [2.5, 97.5])), "median": float(np.median(v))}
out["sec_per_episode_4b"] = None
Path(a.out).write_text(json.dumps(out, indent=1, default=float)); print(json.dumps({k: out[k] for k in out}, default=float)[:1800])
