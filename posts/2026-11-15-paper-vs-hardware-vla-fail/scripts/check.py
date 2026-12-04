"""WS-246 section 6 check: what `rollouts` logged, smolvla_iter0 chunk settings, sizes. Prints only; no score.

  scripts/docker_py.sh -i 0.7 -- projects/vla-fail/check.py
"""
import collections, json
import pandas as pd
from huggingface_hub import HfApi, snapshot_download

F = json.load(open("data/FACTS.json"))
ro, sv = F["rollouts"], F["smolvla_iter0"]
print("FACTS rollouts", ro["repo"], ro["revision"], ro["labels"])
print("FACTS smolvla_iter0", sv["repo"], sv["revision"])
p = snapshot_download(ro["repo"], repo_type="dataset", revision=ro["revision"], allow_patterns=["meta/*", "data/*"])
print("rollouts root", p)
info = json.load(open(p + "/meta/info.json"))
print("fps", info["fps"], "episodes", info["total_episodes"], "frames", info["total_frames"])
print("features", {k: v.get("shape") for k, v in info["features"].items()})
lab = pd.read_csv(p + "/meta/rollout_labels.csv")
print("label columns", lab.columns.tolist())
print(lab.groupby(["policy", "checkpoint", "outcome"]).size().to_string())
df = pd.concat([pd.read_parquet(f) for f in sorted(__import__("glob").glob(p + "/data/*/*.parquet"))])
print("parquet columns", df.columns.tolist())
tasks = p + "/meta/tasks.jsonl"
try:
    print("tasks", open(tasks).read()[:300])
except FileNotFoundError:
    print("tasks.parquet", pd.read_parquet(p + "/meta/tasks.parquet").to_string()[:300])
sz = collections.Counter()
for f in HfApi().list_repo_tree(ro["repo"], repo_type="dataset", revision=ro["revision"], recursive=True):
    if getattr(f, "size", None):
        sz[f.path.split("/")[0]] += f.size
print("repo GB", {k: round(v / 1e9, 2) for k, v in sz.items()})
c = snapshot_download(sv["repo"], revision=sv["revision"])
cfg = json.load(open(c + "/config.json"))
print("smolvla root", c)
print("smolvla", {k: cfg.get(k) for k in ["chunk_size", "n_action_steps", "n_obs_steps", "num_steps", "max_action_dim"]})
print("smolvla input_features", list(cfg.get("input_features", {}).keys()), "output", cfg.get("output_features"))
