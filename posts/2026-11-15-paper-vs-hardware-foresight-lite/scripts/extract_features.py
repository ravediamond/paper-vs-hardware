"""WS-251 per-step frozen features of the 69 labelled rollouts: V-JEPA 2 encoder (no AC predictor) or DINOv3.

Runs in lerobot-jetson-wm:rc (transformers 5.5.4 has VJEPA2Model and DINOv3ViTModel) via projects/foresight/run_extract.sh.
  python extract_features.py --model vjepa2|dinov3 --data SNAPSHOT --labels CSV --out DIR [--episodes 0,1] [--max-frames N]
Per step t and per camera (front_top, wrist): dinov3 = pooler output of frame t (224 px); vjepa2 = mean over patch tokens of
the 2-frame clip (t-1, t) (one tubelet, 256 px; t=0 repeats frame 0). The two cameras are concatenated.
One npz per episode (z: T x D float16, end = reset_start or T), resumable; one log line per episode.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
MODELS = {"vjepa2": ("facebook/vjepa2-vitl-fpc64-256", 256), "dinov3": ("facebook/dinov3-vits16-pretrain-lvd1689m", 224)}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", default="")
    ap.add_argument("--max-frames", type=int, default=0, help="checks only")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    import torch, torch.nn.functional as F
    from transformers import AutoModel
    from so101_harness.episodes import TOP, WRIST, EpisodeDataset

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    name, px = MODELS[a.model]
    model = AutoModel.from_pretrained(name, torch_dtype=torch.float16).to(dev).eval()
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1); std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    ds = EpisodeDataset(a.data)
    lab = pd.read_csv(a.labels); lab = lab[lab.outcome.isin(["success", "failure"])]
    eps = [int(x) for x in a.episodes.split(",")] if a.episodes else [int(x) for x in lab.episode_index]
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"{time.strftime('%H:%M:%S')} {name} on {dev}, {len(eps)} episodes", flush=True)

    def prep(frames):  # list of HWC uint8 -> (N, 3, px, px) normalised fp16
        t = torch.from_numpy(np.stack(frames)).to(dev).permute(0, 3, 1, 2).float() / 255.0
        t = F.interpolate(t, size=(px, px), mode="bilinear", align_corners=False)
        return ((t - mean) / std).half()

    @torch.no_grad()
    def encode(cur, prev):
        x = prep(cur)
        if a.model == "dinov3":
            return model(pixel_values=x).pooler_output.float()
        clip = torch.stack([prep(prev), x], 1)  # (N, 2, 3, px, px)
        h = model(pixel_values_videos=clip, skip_predictor=True).last_hidden_state
        return h.mean(1).float()

    for n, ep in enumerate(eps):
        f = a.out / f"ep{ep:03d}.npz"
        if f.exists():
            print(f"[{n + 1}/{len(eps)}] ep {ep} done, skip", flush=True); continue
        t0 = time.perf_counter()
        r = lab[lab.episode_index == ep].iloc[0]
        T = len(ds.states(ep))
        end = T if int(r.reset_start) < 0 else min(int(r.reset_start), T)
        feats, idx, buf = [], [], {TOP: ([], []), WRIST: ([], [])}
        last = {TOP: None, WRIST: None}

        def flush():
            if idx:
                feats.append(torch.cat([encode(*buf[c]) for c in (TOP, WRIST)], 1).cpu().numpy())
                for c in buf: buf[c][0].clear(), buf[c][1].clear()
                idx.clear()

        for (i, top), (j, wrist) in zip(ds.iter_frames(ep, TOP), ds.iter_frames(ep, WRIST)):
            if i != j:
                raise RuntimeError(f"episode {ep}: camera frames out of step ({i} vs {j})")
            if a.max_frames and i >= a.max_frames:
                break
            for c, img in ((TOP, top), (WRIST, wrist)):
                buf[c][0].append(img); buf[c][1].append(last[c] if last[c] is not None else img); last[c] = img
            idx.append(i)
            if len(idx) == a.batch:
                flush()
        flush()
        z = np.concatenate(feats).astype(np.float16)
        np.savez(f, z=z, end=end, T=T, outcome=str(r.outcome), policy=str(r.policy))
        print(f"[{n + 1}/{len(eps)}] ep {ep} {r.outcome} z={z.shape} end={end} {time.perf_counter() - t0:.1f}s", flush=True)
    print("EXTRACTION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
