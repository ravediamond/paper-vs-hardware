"""Seeded 400-episode ArmnetBench sample, 200 success / 200 failure (PROTOCOL §2, seed 0). Usage: make_sample.py <meta_dir> <out.csv>"""
import sys, glob, pandas as pd, numpy as np
meta, out = sys.argv[1:3]
e = pd.read_parquet(glob.glob(meta + "/episodes/**/*.parquet", recursive=True)[0])
e["task"] = e.tasks.apply(lambda t: str(t[0]) if hasattr(t, "__len__") and not isinstance(t, str) else str(t))
print(e.success.value_counts(dropna=False).to_dict(), e.success_class.value_counts(dropna=False).to_dict(), e.policy_type.value_counts(dropna=False).to_dict())
e = e[e.success.notna() & (e.policy_type.astype(str) != "teleoperated")]
e = e[e.success_class.astype(str).isin(["successful", "failure"])]
rng = np.random.RandomState(0)
parts = [g.loc[rng.permutation(g.index)[:200]] for _, g in e.groupby(e.success_class.astype(str))]
s = pd.concat(parts).sort_values("episode_index")
cols = ["episode_index", "success_class", "policy_type", "length", "task"] + [c for c in e.columns if c.startswith("videos/observation.images.") and c.split("/")[-1] in ("chunk_index", "file_index", "from_timestamp", "to_timestamp") and ("top" in c or "wrist" in c)]
s[cols].to_csv(out, index=False)
print(len(s), s.success_class.astype(str).value_counts().to_dict(), "tasks:", s.task.nunique())
