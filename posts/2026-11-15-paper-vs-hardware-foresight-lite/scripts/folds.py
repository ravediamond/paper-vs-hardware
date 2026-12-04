"""Leave-one-policy-out folds for WS-251, written before any training.

Usage: python folds.py --out projects/foresight/folds.json
Rollouts: one fold per `policy` in meta/rollout_labels.csv (success/failure rows only).
ArmnetBench: one fold per `policy_type`, teleoperated episodes excluded, label = the dataset's `success` column.
"""
import argparse, glob, json
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download

FACTS = json.load(open(Path(__file__).resolve().parents[2] / "data/FACTS.json"))


def snap(key, allow):
    f = FACTS[key]
    return Path(snapshot_download(f["repo"], repo_type="dataset", revision=f["revision"], allow_patterns=allow))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"rule": "leave-one-policy-out", "revisions": {k: FACTS[k]["revision"] for k in ("rollouts", "armnetbench")}}

    lab = pd.read_csv(snap("rollouts", ["meta/*"]) / "meta/rollout_labels.csv")
    lab = lab[lab.outcome.isin(["success", "failure"])]
    out["rollouts"] = {p: {"episodes": sorted(int(i) for i in g.episode_index),
                           "success": int((g.outcome == "success").sum()), "failure": int((g.outcome == "failure").sum())}
                       for p, g in lab.groupby("policy")}

    root = snap("armnetbench", ["meta/*"])
    eps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "meta/episodes/**/*.parquet"), recursive=True))])
    eps = eps[eps.policy_type != "teleoperated"]
    out["armnetbench"] = {p: {"episodes": sorted(int(i) for i in g.episode_index),
                              "success": int((g.success == 1).sum()), "failure": int((g.success == 0).sum()),
                              "suboptimal_as_failure": int((g.success_class == "suboptimal").sum())}
                          for p, g in eps.groupby("policy_type")}
    for k in ("rollouts", "armnetbench"):
        print(k, {p: (v["success"], v["failure"]) for p, v in out[k].items()},
              "total", sum(len(v["episodes"]) for v in out[k].values()))
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
