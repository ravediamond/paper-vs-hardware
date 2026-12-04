"""WS-253: FreeBar (2610.14997) against RTC, prefix overwrite and naive async on our SmolVLA, offline on the Orin.
Protocol: projects/freebar/PROTOCOL.md (frozen 77034e04). Setup is G13b's (scripts/run_g13b_rtc_offline.py is imported,
unchanged): same checkpoint, 20 bowls episodes (seed 0), s = 25, d in {8, 12, 20}, same noise per boundary for every method.

FreeBar is our implementation of the paper's closed form (the authors' code has GR00T and Kinetix backbones only):
  x1 = x_t - t v (LeRobot convention, t = noise level, 1 -> 0); tau = t; error e = x1 - Y; weights w (eq 11);
  g = -w e;  h = -0.5 sum (w e)^2 (prefix w = 1);  b = -alpha h / max(tau, 1/lam_max);
  lam = clip((b - g.v_fb) / (|g|^2 + eps), 0, lam_max) with v_fb = -v;  v' = v - lam g.
Usage (inside lerobot-jetson, via shared/gate/jetson_run.sh --python): see projects/freebar/README.md.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2] / "2026-10-30-paper-vs-hardware-pact"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import run_g13b_rtc_offline as g  # noqa: E402

METHODS = ("naive", "identity", "exact", "overwrite", "freebar")


def freebar_weights(d: int, end: int, total: int, beta: float) -> torch.Tensor:
    """Paper eq 11: 1 on [0, d), exp(-beta (i - d + 1) / (end - d)) on [d, end), 0 after."""
    w = torch.zeros(total)
    d = min(d, end)
    w[:d] = 1.0
    if end > d:
        i = torch.arange(d, end, dtype=torch.float32)
        w[d:end] = torch.exp(-beta * (i - d + 1.0) / (end - d))
    return w


class FreeBarProcessor(g.GuidedProcessor):
    def __init__(self, alpha: float = 10.0, lam_max: float = 5.0, decay: float = 3.0) -> None:
        self.method, self.beta = "freebar", decay
        self.alpha, self.lam_max, self.decay = alpha, lam_max, decay
        self.rtc_config = type("Cfg", (), {"execution_horizon": None, "debug": False})()

    def denoise_step(self, x_t, prev_chunk_left_over, inference_delay, time, original_denoise_step_partial,
                     execution_horizon=None):
        t = float(time.flatten()[0]) if torch.is_tensor(time) else float(time)
        if prev_chunk_left_over is None:
            return original_denoise_step_partial(x_t)
        squeeze = x_t.dim() == 2
        x = x_t.unsqueeze(0) if squeeze else x_t
        H = x.shape[1]
        end = min(execution_horizon or prev_chunk_left_over.shape[-2], prev_chunk_left_over.shape[-2])
        W = freebar_weights(int(inference_delay), end, H, self.decay).to(x).view(1, H, 1)
        Y = self._pad(prev_chunk_left_over, x)
        with torch.no_grad():
            v = original_denoise_step_partial(x)
            x1 = x - t * v
            we = W * (x1 - Y)
            h = -0.5 * (we ** 2).sum(dim=(1, 2), keepdim=True)
            gv = -we  # g = -w e (code and eq 3)
            tau = max(t, 1.0 / self.lam_max)
            b = -self.alpha * h / tau
            g_dot_v = (gv * (-v)).sum(dim=(1, 2), keepdim=True)  # v_fb = -v
            lam = ((b - g_dot_v) / ((gv ** 2).sum(dim=(1, 2), keepdim=True) + 1e-8)).clamp(0.0, self.lam_max)
            out = v - lam * gv
        return out.squeeze(0) if squeeze else out


def build_model(policy_path: str, device: str, beta: float) -> g.LeRobotSmolVLA:
    m = g.LeRobotSmolVLA(policy_path, device, beta)
    m.processors["freebar"] = FreeBarProcessor()
    return m


def metrics(a_prev, a_new, s, d, rec):
    out = g.boundary_metrics(a_prev, a_new, s, d, rec)
    out["jump_deg"] = float(np.linalg.norm(a_new[d, g.ARM] - a_prev[s + d - 1, g.ARM]))
    return out


def sync(dev):
    if dev.startswith("cuda"):
        torch.cuda.synchronize()


def timing(model, ep, s, delays, repeats):
    prev = model.predict(ep["obs"][0], model.noise(1), "naive", 0, None)
    out = {}
    for m in METHODS:
        for d in (delays if m != "naive" else delays[:1]):
            ms = []
            for i in range(repeats + 2):
                sync(model.device)
                t0 = time.perf_counter()
                model.predict(ep["obs"][s], model.noise(2), m, d, None if m == "naive" else prev[s:])
                sync(model.device)
                if i >= 2:
                    ms.append((time.perf_counter() - t0) * 1e3)
            a = np.array(ms)
            out[m if m == "naive" else f"{m}_d{d}"] = {"mean": float(a.mean()), "median": float(np.median(a)),
                                                       "p95": float(np.percentile(a, 95)), "n": len(a)}
    return out


def study(model, root, chosen, s, delays, image_map, out_dir, seed):
    rows_f = out_dir / "rows.jsonl"
    done = set()
    if rows_f.exists():
        done = {json.loads(l)["episode"] for l in rows_f.read_text().splitlines() if l}
    for e, epi in enumerate(chosen):
        if e in done:
            continue
        ep = g.load_episode(root, epi, s, model.image_keys, image_map)
        H, T, rows = model.horizon, ep["T"], []
        for t in range(s, T - H, s):
            prev = model.predict(ep["obs"][t - s], model.noise(seed * 1_000_003 + e * 10_007 + t), "naive", 0, None)
            prev_robot = model.to_robot(prev)
            noise = model.noise(seed * 1_000_003 + e * 10_007 + t + 1)
            naive = model.predict(ep["obs"][t], noise, "naive", 0, None)
            for d in delays:
                for m in METHODS:
                    new = naive if m == "naive" else model.predict(ep["obs"][t], noise, m, d, prev[s:])
                    rows.append({"episode": e, "t": t, "d": d, "method": m,
                                 **metrics(prev_robot, model.to_robot(new), s, d, ep["actions"][t:])})
        with rows_f.open("a") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        print(f"episode {e} ({epi}): {len(rows)} rows", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-path", required=True)
    ap.add_argument("--revision")
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--s", type=int, default=25)
    ap.add_argument("--delays", default="8,12,20")
    ap.add_argument("--beta", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mode", choices=["shapes", "timing", "study"], required=True)
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from so101_harness.episodes import download
    g.check_hook()
    path = a.policy_path
    if a.revision:
        from huggingface_hub import snapshot_download
        path = snapshot_download(a.policy_path, revision=a.revision)
    root = download(a.repo_id, with_videos=True)
    delays = [int(x) for x in a.delays.split(",")]
    chosen = g.choose_episodes(root, a.episodes, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    model = build_model(path, a.device, a.beta)
    meta = {"policy_path": a.policy_path, "revision": a.revision, "repo_id": a.repo_id, "episodes": chosen, "s": a.s,
            "delays": delays, "beta_rtc": a.beta, "seed": a.seed, "device": a.device,
            "freebar": {"alpha": 10.0, "lam_max": 5.0, "decay": 3.0}}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2))
    if a.mode == "shapes":
        ep = g.load_episode(root, chosen[0], a.s, model.image_keys, {})
        prev = model.predict(ep["obs"][0], model.noise(1), "naive", 0, None)
        print("frames kept", len(ep["obs"]), "T", ep["T"], "chunk", tuple(prev.shape), "leftover", tuple(prev[a.s:].shape))
        for m in METHODS:
            new = model.predict(ep["obs"][a.s], model.noise(2), m, delays[0], None if m == "naive" else prev[a.s:])
            r = metrics(model.to_robot(prev), model.to_robot(new), a.s, delays[0], ep["actions"][a.s:])
            print(m, tuple(new.shape), {k: round(v, 3) for k, v in r.items()})
    elif a.mode == "timing":
        ep = g.load_episode(root, chosen[0], a.s, model.image_keys, {})
        (a.out / "timing.json").write_text(json.dumps({"meta": meta, "ms": timing(model, ep, a.s, delays, a.repeats)}, indent=2))
    else:
        study(model, root, chosen, a.s, delays, {}, a.out, a.seed)


if __name__ == "__main__":
    main()
