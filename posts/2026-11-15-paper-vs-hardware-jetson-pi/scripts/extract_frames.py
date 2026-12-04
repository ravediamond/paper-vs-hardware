"""Extract 50 frame pairs (front_top, wrist) from the 25 val episodes of the bowls split. Usage: extract_frames.py OUT_DIR"""
import sys, json, glob, os
import pyarrow.parquet as pq, av
from PIL import Image
out = sys.argv[1]; os.makedirs(out, exist_ok=False)
D = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--ravediamond--so101_bowls_all_trimmed/snapshots/4e5c6fda8dc5ce2252214bc086181d3df8b594b0"))[0]
val = json.load(open("projects/vla-jepa-world-model/wm_train/split.json"))["val_episodes"]
eps = pq.read_table(glob.glob(D + "/meta/episodes/*/*.parquet")[0]).to_pylist()
data = {}
for f in sorted(glob.glob(D + "/data/chunk-*/*.parquet")):
    t = pq.read_table(f, columns=["episode_index", "frame_index", "observation.state"]).to_pylist()
    for r in t: data[(r["episode_index"], r["frame_index"])] = r["observation.state"]
cams = ["front_top_camera", "wrist_camera"]
man = []
for e in eps:
    if e["episode_index"] not in val: continue
    for frac in (0.25, 0.6):
        fi = int(e["length"] * frac); rec = {"ep": e["episode_index"], "frame": fi, "text": e["tasks"][0], "state": data[(e["episode_index"], fi)]}
        for cam in cams:
            k = f"videos/observation.images.{cam}/"
            path = f"{D}/videos/observation.images.{cam}/chunk-{e[k+'chunk_index']:03d}/file-{e[k+'file_index']:03d}.mp4"
            ts = e[k + "from_timestamp"] + fi / 30
            c = av.open(path); s = c.streams.video[0]
            c.seek(int(max(ts - 1, 0) / s.time_base), stream=s)
            for fr in c.decode(s):
                if fr.time >= ts - 1e-3:
                    p = f"{out}/ep{e['episode_index']}_f{fi}_{cam}.png"; fr.to_image().save(p); rec[cam] = p; break
            c.close()
        man.append(rec)
json.dump(man, open(out + "/manifest.json", "w"), indent=1)
print(len(man), "pairs")
