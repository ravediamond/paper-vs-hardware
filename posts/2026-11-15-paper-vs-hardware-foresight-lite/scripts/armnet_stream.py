"""WS-251 ArmnetBench features by streaming (PROTOCOL section 7, deviation 4): fetch the video files of a few episodes,
extract per-step features for each model, write one npz per episode and model, delete each video file after its last
episode. Same features as extract_features.py (dinov3, vjepa2) and the W1 latent (lewm, W1LiveMonitor._encode); the
two cameras are ArmnetBench `front` (in the role of front_top) and `wrist`.
Runs in lerobot-jetson-wm:rc (network on, no HF_HUB_OFFLINE) via projects/foresight/run_armnet_stream.sh.
  python armnet_stream.py --models dinov3,lewm --meta SNAP/meta --folds folds.json --stream DIR --out DIR [--limit N]
Episodes: the 2,099 rollout episodes of folds.json["armnetbench"]; outcome = the dataset's `success` column (suboptimal
counts as failure); end = T (ArmnetBench has no reset segment). Resumable: an episode whose npz exists for every model
is skipped. Disk guard: no download while free space after it would be under --floor-gb.
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))
REPO, REV = "armnet/armnetbench_v01_lerobot_so101", "1db69c82b589c7172ee31a6b8f7ef58d1fc2c663"
CAMS = ("observation.images.front", "observation.images.wrist")
HF = {"vjepa2": ("facebook/vjepa2-vitl-fpc64-256", 256), "dinov3": ("facebook/dinov3-vits16-pretrain-lvd1689m", 224)}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def frames(path, t0, t1, n, fps):
    """(frame_index, RGB uint8) of one episode, as so101_harness.episodes.EpisodeDataset.iter_frames (stride 1)."""
    import av
    nxt = 0
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        c.seek(int(max(t0 - 1.0, 0) / st.time_base), stream=st, backward=True)
        for fr in c.decode(st):
            if fr.time is None or fr.time < t0 - 0.5 / fps:
                continue
            idx = int(round((fr.time - t0) * fps))
            if idx >= n or fr.time >= t1 - 0.5 / fps:
                break
            if idx < nxt:
                continue
            yield idx, fr.to_ndarray(format="rgb24")
            nxt = idx + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--folds", type=Path, required=True)
    ap.add_argument("--stream", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--w1", default="/home/jetson/wm_data/weights_final.pt")
    ap.add_argument("--limit", type=int, default=0, help="checks only: first N episodes")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--floor-gb", type=float, default=10.5)
    a = ap.parse_args()
    import torch, torch.nn.functional as F
    from huggingface_hub import hf_hub_download

    models = a.models.split(",")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    info = json.load(open(a.meta / "info.json")); fps = info["fps"]
    em = pd.concat([pd.read_parquet(f) for f in sorted((a.meta / "episodes").glob("chunk-*/file-*.parquet"))]).set_index("episode_index")
    eps = sorted(e for fo in json.load(open(a.folds))["armnetbench"].values() for e in fo["episodes"])
    eps = eps[: a.limit or None]
    for m in models:
        (a.out / m).mkdir(parents=True, exist_ok=True)
    todo = [e for e in eps if not all((a.out / m / f"ep{e:04d}.npz").exists() for m in models)]

    def vpath(e, cam):
        r = em.loc[e]
        return info["video_path"].format(video_key=cam, chunk_index=int(r[f"videos/{cam}/chunk_index"]), file_index=int(r[f"videos/{cam}/file_index"]))
    last = {}
    for k, e in enumerate(todo):
        for cam in CAMS:
            last[vpath(e, cam)] = k

    enc = {}
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1); std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    for m in models:
        if m == "lewm":
            from so101_harness.w1_live import W1LiveMonitor, preprocess
            mon = W1LiveMonitor.from_checkpoint(a.w1)
            enc[m] = lambda cur, prev, mon=mon: mon._encode([preprocess(x) for x in cur[0]], [preprocess(x) for x in cur[1]]).float()
            continue
        from transformers import AutoModel
        name, px = HF[m]
        net = AutoModel.from_pretrained(name, torch_dtype=torch.float16).to(dev).eval()

        def prep(fr, px=px):
            t = torch.from_numpy(np.stack(fr)).to(dev).permute(0, 3, 1, 2).float() / 255.0
            return ((F.interpolate(t, size=(px, px), mode="bilinear", align_corners=False) - mean) / std).half()

        if m == "dinov3":
            enc[m] = lambda cur, prev, net=net, prep=prep: torch.cat([net(pixel_values=prep(c)).pooler_output.float() for c in cur], 1)
        else:
            enc[m] = lambda cur, prev, net=net, prep=prep: torch.cat(
                [net(pixel_values_videos=torch.stack([prep(p), prep(c)], 1), skip_predictor=True).last_hidden_state.mean(1).float()
                 for c, p in zip(cur, prev)], 1)
    print(f"{time.strftime('%H:%M:%S')} models {models} on {dev}; {len(todo)} of {len(eps)} episodes to do", flush=True)

    def fetch(rel):
        p = a.stream / rel
        if p.exists():
            return p
        while shutil.disk_usage(a.stream).free / 1e9 - 0.25 < a.floor_gb:
            print(f"{time.strftime('%H:%M:%S')} disk guard: {shutil.disk_usage(a.stream).free / 1e9:.1f} GB free, waiting", flush=True)
            time.sleep(300)
        return Path(hf_hub_download(REPO, rel, repo_type="dataset", revision=REV, local_dir=a.stream))

    no_grad = torch.inference_mode()
    for k, e in enumerate(todo):
        t0 = time.perf_counter()
        r = em.loc[e]; T = int(r["length"])
        paths = [fetch(vpath(e, cam)) for cam in CAMS]
        tf = time.perf_counter() - t0
        its = [frames(p, float(r[f"videos/{cam}/from_timestamp"]), float(r[f"videos/{cam}/to_timestamp"]), T, fps) for p, cam in zip(paths, CAMS)]
        out = {m: [] for m in models}; cur = ([], []); prev = ([], []); lastf = [None, None]; n = 0

        def flush():
            if cur[0]:
                with no_grad:
                    for m in models:
                        out[m].append(enc[m](cur, prev).cpu().numpy())
                for b in (*cur, *prev):
                    b.clear()
        for (i, f0), (j, f1) in zip(*its):
            if i != j:
                raise RuntimeError(f"episode {e}: camera frames out of step ({i} vs {j})")
            for c, img in enumerate((f0, f1)):
                cur[c].append(img); prev[c].append(lastf[c] if lastf[c] is not None else img); lastf[c] = img
            n += 1
            if len(cur[0]) == a.batch:
                flush()
        flush()
        if n != T:
            print(f"    ep {e}: decoded {n} of {T} frames", flush=True)
        for m in models:
            z = np.concatenate(out[m]).astype(np.float16)
            np.savez(a.out / m / f"ep{e:04d}.npz", z=z, end=len(z), T=T, outcome="success" if bool(r["success"]) else "failure",
                     policy=str(r["policy_type"]), success_class=str(r["success_class"]))
        for rel in {vpath(e, cam) for cam in CAMS}:
            if last[rel] == k:
                os.remove(a.stream / rel)
        print(f"[{k + 1}/{len(todo)}] ep {e} T={T} n={n} fetch {tf:.0f}s total {time.perf_counter() - t0:.1f}s "
              f"free {shutil.disk_usage(a.stream).free / 1e9:.1f} GB", flush=True)
    print(f"{time.strftime('%H:%M:%S')} STREAM COMPLETE", flush=True)


if __name__ == "__main__":
    main()
