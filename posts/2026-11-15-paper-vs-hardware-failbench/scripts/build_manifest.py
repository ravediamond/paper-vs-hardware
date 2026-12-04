"""Manifest of the 69 own rollouts + the committed 400 ArmnetBench sample. Usage: build_manifest.py <rollouts_root> <armnet_root> <sample.csv> <out.csv>
Columns: ep, source, label(1=success), task, length, fps, {top,wrist}_{chunk,file,t0,t1}."""
import sys, glob, pandas as pd
rr, ar, samp, out = sys.argv[1:5]
rows = []
e = pd.read_parquet(glob.glob(rr + "/meta/episodes/**/*.parquet", recursive=True)[0]).set_index("episode_index")
lab = pd.read_csv(rr + "/meta/rollout_labels.csv"); lab = lab[lab.outcome.isin(["success", "failure"])]
for r in lab.itertuples():
    x = e.loc[r.episode_index]; g = lambda cam, k: x[f"videos/observation.images.{cam}/{k}"]
    rows.append(dict(ep=f"rollouts/{r.episode_index}", source="rollouts", label=int(r.outcome == "success"), task="put the blue bowl in the pink bowl",
                     length=int(r.length), fps=30, **{f"{v}_{k}": g(c, k2) for v, c in (("top", "front_top_camera"), ("wrist", "wrist_camera")) for k, k2 in (("chunk", "chunk_index"), ("file", "file_index"), ("t0", "from_timestamp"), ("t1", "to_timestamp"))}))
s = pd.read_csv(samp)
for r in s.itertuples(index=False):
    d = r._asdict() if hasattr(r, "_asdict") else {}
cols = list(s.columns)
for _, r in s.iterrows():
    rows.append(dict(ep=f"armnetbench/{int(r.episode_index)}", source="armnetbench", label=int(r.success_class == "successful"), task=r.task, length=int(r.length), fps=20,
                     **{f"{v}_{k}": r[f"videos/observation.images.{v}/{k2}"] for v in ("top", "wrist") for k, k2 in (("chunk", "chunk_index"), ("file", "file_index"), ("t0", "from_timestamp"), ("t1", "to_timestamp"))}))
m = pd.DataFrame(rows); m.to_csv(out, index=False)
print(m.groupby(["source", "label"]).size().to_dict())
