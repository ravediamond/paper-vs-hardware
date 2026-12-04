"""WS-252 part J. Reads W1 latents of the 69 rollouts (~/scratch/WS-196/h3_lat, z_clean, actions) and the frozen PROTOCOL.md.
Matching: threshold = median NN distance (L2, initial-frame latent z[0]) among the 44 successes. Failure matched to its nearest
success if distance <= threshold, else unmatched (excluded, counted). Anchors as projects/optta/tta_w1.py (stride 25, context 3,
horizon 25, recorded failing actions); a prediction is optimistic when mean_k ||zhat_k - z_succ[a+k]|| < mean_k ||zhat_k - z_fail[a+k]||
(time-aligned, k=1..25, anchors where the success has a+25 < its end). Episode-level call = more than half of its anchors optimistic
(interpretation choices, exploratory, see RESULT). Baseline: zhat_k = z_fail[a] (copy last frame)."""
import sys, glob, json, numpy as np, torch
sys.path.insert(0, "projects/optta"); sys.path.insert(0, "projects/offline-sprint/kit")
import tta_w1 as T
from metrics import wilson
D = "/home/jetson/scratch/WS-196/h3_lat"
eps = {}
for f in sorted(glob.glob(D + "/ep*.npz")):
    d = np.load(f); eps[int(f[-7:-4])] = dict(z=d["z_clean"], A=d["actions"], end=int(d["end"]), y=str(d["outcome"]))
S = [e for e, v in eps.items() if v["y"] == "success"]; F = [e for e, v in eps.items() if v["y"] == "failure"]
print("n", len(S), len(F), "nan z0", [e for e in eps if np.isnan(eps[e]["z"][0]).any()])
z0 = {e: eps[e]["z"][0] for e in eps}
nn = [float(min(np.linalg.norm(z0[s] - z0[t]) for t in S if t != s)) for s in S]
thr = float(np.median(nn))
m, _ = T.load("cpu")
H = T.HORIZON; rows = []; unmatched = []
for f in F:
    dist = {s: float(np.linalg.norm(z0[f] - z0[s])) for s in S}
    s = min(dist, key=dist.get)
    if dist[s] > thr:
        unmatched.append((f, float(dist[s]))); continue
    zf, zs, A = eps[f]["z"], eps[s]["z"], eps[f]["A"]
    anc = [a for a in T.anchors_of(zf, eps[f]["end"]) if a + H < eps[s]["end"] and not np.isnan(zs[a + 1:a + H + 1]).any()]
    if not anc: unmatched.append((f, -1.0)); continue
    zh = T.imagine(m, zf, A, anc).numpy()
    for i, a in enumerate(anc):
        fut_f, fut_s = zf[a + 1:a + H + 1], zs[a + 1:a + H + 1]
        cp = np.repeat(zf[a][None], H, 0)
        r = dict(f=f, s=s, a=a, d0=dist[s])
        for nm, p in (("wm", zh[i]), ("copy", cp)):
            r[nm + "_toS"] = float(np.linalg.norm(p - fut_s, axis=1).mean()); r[nm + "_toF"] = float(np.linalg.norm(p - fut_f, axis=1).mean())
        rows.append(r)
json.dump(dict(thr=thr, nn_success=nn, unmatched=unmatched, rows=rows), open("runs/WS-252/curewm_rows.json", "w"))
rng = np.random.default_rng(0); fe = sorted({r["f"] for r in rows})
out = dict(threshold=thr, n_failures=len(F), n_matched_with_anchors=len(fe), n_unmatched=len(unmatched), n_anchor_preds=len(rows))
for nm in ("wm", "copy"):
    opt = {e: [r[nm + "_toS"] < r[nm + "_toF"] for r in rows if r["f"] == e] for e in fe}
    epc = np.array([np.mean(v) > 0.5 for v in opt.values()]); frac = np.array([np.mean(v) for v in opt.values()])
    k = int(epc.sum()); lo, hi = wilson(k, len(fe))
    pool = np.array([x for v in opt.values() for x in v])
    bs = [np.mean(frac[rng.integers(0, len(fe), len(fe))]) for _ in range(2000)]
    out[nm] = dict(ep_rate=k / len(fe), k=k, wilson=[lo, hi], anchor_rate=float(pool.mean()), mean_ep_frac=float(frac.mean()),
                   boot_ci_mean_ep_frac=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
json.dump(out, open("runs/WS-252/curewm_result.json", "w"), indent=1); print(json.dumps(out, indent=1))
