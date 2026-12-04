"""WS-249 stage 2 (CPU): chunk-revision disagreement vs gripper events, from the stored chunks of replay.py.

  python3 -I projects/replanmem/score.py --in DIR --stats <dataset>/meta/stats.json --out results/result.json

Disagreement (paper Eq. 1, App. C Table 6 overlap_l2_mean): at re-plan frame t with stride H, U = previous chunk[H:K], V = new chunk[0:K-H],
E = (U - V) / action_std per dim (training-action std from meta/stats.json), score = mean_i ||E_i||_2.
Events (gripper only; object-in-bowl is not derivable from state): mid = (max+min)/2 of the gripper state in the episode; an event is a frame
where the state crosses mid (down = close, up = open). Positive frame = within +-0.5 s (15 frames at 30 fps) of an event. Deviation 1 in PROTOCOL.md.
Scores: disagreement, frame-difference magnitude, elapsed fraction t/len (identity/length null), uniform sampling (random score, seed 0).
Pooled frame-level ROC-AUC (average ranks for ties), 95 % percentile bootstrap over episodes, 2,000 resamples, seed 0.
"""
import argparse, json, glob
import numpy as np
from scipy.stats import rankdata

FPS, TOL = 30, 15


def auc(s, y):
    p = int(y.sum()); n = len(y) - p
    if p == 0 or n == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - p * (p + 1) / 2) / (p * n))


def events(g):
    mid = (g.max() + g.min()) / 2
    side = g > mid
    idx = np.where(side[1:] != side[:-1])[0] + 1
    return [(int(i), "open" if side[i] else "close") for i in idx]


def disagreement(chunks, ts, H, K, std):
    """score at each re-plan frame (index into ts) for stride H: chunks were stored at stride 1 (ts = 0..n-1)."""
    out = {}
    for j in range(H, len(ts), H):
        U = chunks[j - H][H:K]; V = chunks[j][:K - H]
        out[int(ts[j])] = float(np.linalg.norm((U - V) / std, axis=1).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--stats", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit_eps", type=int, default=None)
    ap.add_argument("--print_events", action="store_true")
    a = ap.parse_args()
    std = np.array(json.load(open(a.stats))["action"]["std"], dtype=np.float32)
    files = sorted(glob.glob(a.inp + "/ep*.npz"), key=lambda f: int(f.split("ep")[-1][:-4]))[:a.limit_eps]
    eps = []
    for f in files:
        z = np.load(f)
        assert int(z["k"]) == 1
        g = z["state"][:, 5]; ev = events(g); n = len(g)
        y = np.zeros(n, int)
        for i, _ in ev:
            y[max(0, i - TOL):i + TOL + 1] = 1
        eps.append(dict(ep=int(f.split("ep")[-1][:-4]), n=n, ev=ev, y=y, z=z))
        if a.print_events:
            print("ep", eps[-1]["ep"], "frames", n, "gripper [min,max]", float(g.min()), float(g.max()), "events", ev, "positive frames", int(y.sum()))
    rng = np.random.default_rng(0)
    configs = [(1, 8, "primary"), (4, 8, "secondary"), (1, 50, "secondary"), (4, 50, "secondary")]
    res = {"n_episodes": len(eps), "events": {str(e["ep"]): e["ev"] for e in eps}, "configs": {}}

    def rows(H, K):
        out = []
        for e in eps:
            d = disagreement(e["z"]["chunks"], e["z"]["t"], H, K, std)
            t = np.array(sorted(d))
            r = np.random.default_rng(1000 + e["ep"]).random(len(t))
            out.append(dict(y=e["y"][t], dis=np.array([d[i] for i in t]), fd=e["z"]["framediff"][t], el=t / e["n"], uni=r,
                            typ=[None] * len(t), t=t))
        return out

    def pooled(rs, key, idx=None):
        idx = range(len(rs)) if idx is None else idx
        return auc(np.concatenate([rs[i][key] for i in idx]), np.concatenate([rs[i]["y"] for i in idx]))

    for H, K, tag in configs:
        rs = rows(H, K)
        c = {"role": tag, "H": H, "K": K}
        for key, name in [("dis", "disagreement"), ("fd", "frame_difference"), ("el", "elapsed_time_null"), ("uni", "uniform_random")]:
            pt = pooled(rs, key)
            bs = [pooled(rs, key, rng.integers(0, len(rs), len(rs))) for _ in range(2000)]
            c[name] = {"auc": pt, "ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]}
        c["per_episode_auc_disagreement"] = {str(e["ep"]): auc(r["dis"], r["y"]) for e, r in zip(eps, rs)}
        for typ in ("close", "open"):  # exploratory: positives of one type only vs all negatives
            ys = []
            for e, r in zip(eps, rs):
                yy = np.zeros(e["n"], int)
                for i, tp in e["ev"]:
                    if tp == typ:
                        yy[max(0, i - TOL):i + TOL + 1] = 1
                near_other = e["y"] - yy > 0
                m = ~(near_other & (yy == 0))
                ys.append((r["dis"][m[r["t"]]], yy[r["t"]][m[r["t"]]]))
            res.setdefault("exploratory", {})[f"H{H}_K{K}_{typ}"] = auc(np.concatenate([a_[0] for a_ in ys]), np.concatenate([a_[1] for a_ in ys]))
        c["n_scored_frames"] = int(sum(len(r["y"]) for r in rs)); c["n_positive_frames"] = int(sum(r["y"].sum() for r in rs))
        res["configs"][f"H{H}_K{K}"] = c
    p = res["configs"]["H1_K8"]["disagreement"]
    res["G1"] = {"bar": 0.85, "primary": "H1_K8", "auc": p["auc"], "ci95": p["ci95"],
                 "point_estimate_reading": "meets bar" if p["auc"] >= 0.85 else "below bar",
                 "ci_straddles_bar": bool(p["ci95"][0] < 0.85 <= p["ci95"][1]),
                 "note": "protocol does not define 'not proven' (BARS.md readback, G); point estimate and CI both reported, no verdict invented"}
    res["caveats"] = ["memory benefit is closed-loop and not tested here",
                      "demo-based validation cannot see initiation failures; open-loop error is not a success proxy",
                      "smolvla_iter0 was trained on all 182 bowls episodes incl. these 10 (in-sample), journal/workstack/notes/WS-167.md",
                      "object-in-bowl frame not derivable from state: gripper events only"]
    json.dump(res, open(a.out, "w"), indent=1)
    for k, c in res["configs"].items():
        print(k, c["role"], {n: round(c[n]["auc"], 3) for n in ("disagreement", "frame_difference", "elapsed_time_null", "uniform_random")})
    print("G1", res["G1"])


if __name__ == "__main__":
    main()
