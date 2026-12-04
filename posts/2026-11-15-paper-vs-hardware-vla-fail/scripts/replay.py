"""WS-246 replay: smolvla_iter0 on logged observations, re-planned every k frames (deviation: replay, not the deployed chunks).

  scripts/docker_py.sh -i 0.7 -e HF_HOME=/hf -e HF_HUB_OFFLINE=0 -- projects/vla-fail/replay.py --stage fit|roll --out DIR

Per re-plan frame t (t = 0, k, 2k, ...):
  - LLMD feature (PROTOCOL 3b, eq. 1-3 p4): input of action_out_proj at the FIRST denoise step from one fixed prior noise a0*
    (seed 0, shared by all frames) = last-layer expert token features before the action head, shape (H, d).
    SmolVLA integrates from noise at time 1 to 0; its first step is the paper's flow time t = 0 (the noise end).
  - ACC chunk (eq. 5 p5): one full sample with fresh noise from a seeded generator (seed 0 + frame counter), raw action units.
stage fit: bowls fine-tuning set minus held-out (10 highest indices), every k-th frame; accumulates per-token sum and
           sum of outer products (float64) -> fit.npz with mu (H, d) and precision (H, d, d) of Sigma_s + lambda I.
stage roll: the 69 `rollouts` at the FACTS revision; per episode npz: chunks (n, H, 6), t, llmd (n,), state, action.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch


class _Stop(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fit", "roll"], required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10); ap.add_argument("--lam", type=float, default=1e-6)
    ap.add_argument("--limit_eps", type=int, default=None); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    F = json.load(open("data/FACTS.json"))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ckpt = snapshot_download(F["smolvla_iter0"]["repo"], revision=F["smolvla_iter0"]["revision"])
    policy = SmolVLAPolicy.from_pretrained(ckpt).to("cuda").eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=ckpt,
                                        preprocessor_overrides={"device_processor": {"device": "cuda"}},
                                        postprocessor_overrides={"device_processor": {"device": "cpu"}})
    H, A = policy.config.chunk_size, policy.config.max_action_dim
    g = torch.Generator(device="cpu").manual_seed(a.seed)
    a0 = torch.randn(1, H, A, generator=g)  # the fixed prior noise a0*
    cap = {"on": False, "x": None}

    def hook(mod, inp):
        if cap["on"]:
            cap["x"] = inp[0][0].float().cpu().numpy()
            raise _Stop
    policy.model.action_out_proj.register_forward_pre_hook(hook)

    def feature(obs):
        cap["on"] = True
        try:
            policy.predict_action_chunk(pre(obs), noise=a0)
        except _Stop:
            pass
        cap["on"] = False
        return cap["x"]

    if a.stage == "fit":
        key = "so101_bowls_all_trimmed"; ds_rev = F[key]["revision"]; repo = F[key]["repo"]
        n_tot = F[key]["episodes"]; eps = list(range(n_tot - 10))
    else:
        key = "rollouts"; ds_rev = F[key]["revision"]; repo = F[key]["repo"]
        eps = list(range(F[key]["labels"]["episodes"]))
    root = snapshot_download(repo, repo_type="dataset", revision=ds_rev)
    if a.limit_eps:
        eps = eps[:a.limit_eps]
    S1 = S2 = None; nfit = 0; ctr = 0; t0 = time.time(); tim = []
    for e in eps:
        ds = LeRobotDataset(repo, root=root, episodes=[e], revision=ds_rev, video_backend="pyav")
        n = len(ds); chunks, ts, ll, st, ac = [], [], [], [], []
        for i in range(n):
            if a.stage == "roll":
                row = ds.hf_dataset[i]
                st.append(np.asarray(row["observation.state"], np.float32)); ac.append(np.asarray(row["action"], np.float32))
            if i % a.k:
                continue
            it = ds[i]
            obs = {kk: v for kk, v in it.items() if kk.startswith("observation.")}; obs["task"] = it["task"]
            with torch.no_grad():
                torch.cuda.synchronize(); c0 = time.perf_counter()
                f = feature(obs).astype(np.float64)
                torch.cuda.synchronize(); c1 = time.perf_counter()
                if a.stage == "fit":
                    if S1 is None:
                        S1 = np.zeros_like(f); S2 = np.zeros((f.shape[0], f.shape[1], f.shape[1]))
                    S1 += f; S2 += np.einsum("sd,se->sde", f, f); nfit += 1
                    continue
                gi = torch.Generator(device="cpu").manual_seed(a.seed * 1000003 + ctr); ctr += 1
                nz = torch.randn(1, H, A, generator=gi)
                ch = post(policy.predict_action_chunk(pre(obs), noise=nz))[0].float().cpu().numpy()
                torch.cuda.synchronize(); c2 = time.perf_counter()
            d = f - FIT["mu"]
            ll.append(float(np.max(np.einsum("sd,sde,se->s", d, FIT["P"], d))))
            c3 = time.perf_counter()
            tim.append((c1 - c0, c2 - c1, c3 - c2))
            chunks.append(ch[:, :6]); ts.append(i)
        if a.stage == "roll":
            np.savez(out / f"ep{e}.npz", chunks=np.stack(chunks), t=np.array(ts), llmd=np.array(ll),
                     state=np.stack(st), action=np.stack(ac), k=a.k)
        print(e, n, nfit or len(ts), round(time.time() - t0), "s", flush=True)
        if a.stage == "fit" and e == eps[0]:
            pass
    if a.stage == "fit":
        mu = S1 / nfit
        cov = S2 / nfit - np.einsum("sd,se->sde", mu, mu)
        cov = cov * nfit / (nfit - 1)
        P = np.linalg.inv(cov + a.lam * np.eye(cov.shape[-1])[None])
        np.savez(out / "fit.npz", mu=mu, P=P, n=nfit, lam=a.lam)
        ev = np.linalg.eigvalsh(cov)
        json.dump({"n_frames": nfit, "episodes": len(eps), "k": a.k, "lam": a.lam, "H": int(mu.shape[0]), "d": int(mu.shape[1]),
                   "min_eig": float(ev.min()), "max_eig": float(ev.max()), "revision": ds_rev, "ckpt": ckpt},
                  open(out / "fit_meta.json", "w"), indent=1)
    else:
        tim = np.array(tim)
        json.dump({"k": a.k, "episodes": eps, "seed": a.seed, "revision": ds_rev, "ckpt": ckpt,
                   "ms_llmd_feature_median": float(np.median(tim[:, 0]) * 1e3), "ms_chunk_median": float(np.median(tim[:, 1]) * 1e3),
                   "ms_mahalanobis_median": float(np.median(tim[:, 2]) * 1e3), "n_calls": len(tim),
                   "note": "timed in the replay, outside the maxn window unless the log says otherwise"},
                  open(out / "meta.json", "w"), indent=1)


FIT = {}

if __name__ == "__main__":
    import sys
    if "--stage" in sys.argv and sys.argv[sys.argv.index("--stage") + 1] == "roll":
        o = sys.argv[sys.argv.index("--out") + 1]
        z = np.load(Path(o).parent / "fit" / "fit.npz")
        FIT.update(mu=z["mu"], P=z["P"])
    main()
