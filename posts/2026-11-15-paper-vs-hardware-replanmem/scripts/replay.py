"""WS-249 stage 1: replay smolvla_iter0 on the held-out bowls demos, re-planning every k steps; store every predicted chunk.

  scripts/docker_py.sh -i 0.7 -m 11g -- projects/replanmem/replay.py --ckpt /hf/hub/models--.../snapshots/<rev> --root <dataset snapshot> --k K --out DIR

For each episode and each re-plan frame t = 0, k, 2k, ... the chunk predicted from the dataset observation at t (checkpoint's own pre/post
processors, raw dataset units) is stored as chunks[t] with shape (H, 6). Also stores the per-frame state, action and the
frame-difference magnitude (mean abs pixel difference of the front camera between consecutive frames) for the baseline.
Scoring (disagreement, events, AUC) is projects/replanmem/score.py, on CPU, from these files only.
"""
import argparse, json, time
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--repo", default="ravediamond/so101_bowls_all_trimmed")
    ap.add_argument("--revision", default="4e5c6fda8dc5ce2252214bc086181d3df8b594b0")
    ap.add_argument("--episodes", default="172,173,174,175,176,177,178,179,180,181")
    ap.add_argument("--limit_eps", type=int, default=None, help="checks: first N episodes only")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from pathlib import Path
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    policy = SmolVLAPolicy.from_pretrained(a.ckpt).to(dev).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=a.ckpt,
                                        preprocessor_overrides={"device_processor": {"device": a.device}},
                                        postprocessor_overrides={"device_processor": {"device": "cpu"}})
    eps = [int(x) for x in a.episodes.split(",")]
    if a.limit_eps:
        eps = eps[:a.limit_eps]
    torch.manual_seed(a.seed)
    cam = "observation.images.front_top_camera"
    t0 = time.time()
    for e in eps:
        ds = LeRobotDataset(a.repo, root=a.root, episodes=[e], revision=a.revision, video_backend="pyav")
        n = len(ds)
        chunks, ts, st, ac, fd, prev = [], [], [], [], [], None
        for i in range(n):
            it = ds[i]
            img = it[cam].float().numpy()
            fd.append(0.0 if prev is None else float(np.abs(img - prev).mean())); prev = img
            st.append(it["observation.state"].float().numpy()); ac.append(it["action"].float().numpy())
            if i % a.k == 0:
                obs = {kk: v for kk, v in it.items() if kk.startswith("observation.")}
                obs["task"] = it["task"]
                with torch.no_grad():
                    ch = post(policy.predict_action_chunk(pre(obs)))[0].float().cpu().numpy()
                chunks.append(ch[:, :6]); ts.append(i)
        np.savez(out / f"ep{e}.npz", chunks=np.stack(chunks), t=np.array(ts), state=np.stack(st), action=np.stack(ac),
                 framediff=np.array(fd), k=a.k)
        print(e, n, np.stack(chunks).shape, round(time.time() - t0), "s", flush=True)
    json.dump({"ckpt": a.ckpt, "k": a.k, "episodes": eps, "seed": a.seed}, open(out / "meta.json", "w"))


if __name__ == "__main__":
    main()
