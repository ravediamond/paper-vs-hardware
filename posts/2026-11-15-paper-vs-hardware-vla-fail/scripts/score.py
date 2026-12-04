"""WS-246 scoring from the replay files only (CPU). PROTOCOL.md sections 3b, 5, 7b; owner go WS-246 resolutions:
D2 heuristic = joint-velocity stall rule of scripts/s29_score.py; bootstrap 10,000 resamples, seed 0; D1 uses the AUROC point.

  python3 -I scripts/score.py --roll data/roll --out out/score.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import auroc, wilson  # noqa: E402

B, SEED, FPS, R, ALPHA_S, VMIN, ALPHA = 10_000, 0, 30, 10, 0.9, 0.01, 0.05
SMOLVLA = ("smolvla", "smolvla_vlacpp", "smolvla_vlacpp_fa")


def acc_trace(chunks):
    """eq. (4)-(6) p5: raw ACC per re-plan (first one has no previous chunk), then EMA alpha = 0.9."""
    H = chunks.shape[1]
    raw = [0.0]
    for j in range(1, len(chunks)):
        prev, cur = chunks[j - 1][R:H], chunks[j][:H - R]                     # a^{t-1}_{R+i}, a^t_i, i = 1..H-R
        v = np.maximum(cur.max(0) - cur.min(0), VMIN)                        # eq. (4) on the new chunk's s = 1..H-R
        raw.append(float(np.mean(np.abs(prev - cur) / v)))                   # eq. (5): 1/(D(H-R)) sum
    s, out = 0.0, []
    for j, x in enumerate(raw):
        s = x if j == 1 else ALPHA_S * s + (1 - ALPHA_S) * x                 # eq. (6); smoothing starts at the first defined value
        out.append(s if j else np.nan)
    return np.array(out)


def stall_trace(states, deg_s):
    """scripts/s29_score.py stall rule (smoothed_speed + stall_trace), re-written because stall_trace there reads an
    undefined name `v` (len(v)); same arithmetic: seconds since any joint's 0.5 s trailing-median speed exceeded deg_s."""
    v = np.abs(np.diff(states, axis=0, prepend=states[:1])) * FPS
    w = max(1, int(0.5 * FPS))
    sp = np.stack([np.median(v[max(0, i - w + 1): i + 1], axis=0) for i in range(len(v))])
    out, run = np.zeros(len(sp)), 0
    for i, m in enumerate((sp > deg_s).any(axis=1)):
        run = 0 if m else run + 1
        out[i] = run / FPS
    return out


def avg_rank(x):
    return pd.Series(x).rank(method="average").to_numpy() / len(x)


def conformal_tau(cal):
    """Constant conformal threshold at significance ALPHA on calibration-success episode maxima."""
    n = len(cal); q = int(np.ceil((n + 1) * (1 - ALPHA)))
    return np.inf if q > n else float(np.sort(cal)[q - 1])


def boot_auc(y, s, b=B, seed=SEED):
    rng = np.random.default_rng(seed); out = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            out.append(auroc(s[i][y[i] == 0], s[i][y[i] == 1]))
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def paired_delta(y, a, c, b=B, seed=SEED):
    rng = np.random.default_rng(seed); d = []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        yy = y[i]
        if yy.min() != yy.max():
            d.append(auroc(a[i][yy == 0], a[i][yy == 1]) - auroc(c[i][yy == 0], c[i][yy == 1]))
    pt = auroc(a[y == 0], a[y == 1]) - auroc(c[y == 0], c[y == 1])
    return [float(pt)] + [float(x) for x in np.percentile(d, [2.5, 97.5])]


def aucpr(y, s):
    o = np.argsort(-s); yy = y[o]; tp = np.cumsum(yy); prec = tp / np.arange(1, len(y) + 1)
    return float(np.sum(prec * yy) / yy.sum())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--roll", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default=None)
    a = ap.parse_args()
    lab_p = a.labels or str(ROOT / "data" / "rollout_labels.csv")
    lab = pd.read_csv(lab_p)
    deg_s = json.load(open(ROOT / "data" / "stall_calibration.json"))["stall_deg_s"]
    rows, traces = [], {}
    for r in lab.itertuples():
        f = Path(a.roll) / f"ep{r.episode_index}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        acc, ll, t = acc_trace(z["chunks"]), z["llmd"], z["t"]
        st = stall_trace(z["state"], deg_s)
        T = len(z["state"])
        traces[r.episode_index] = (t, acc, ll, T)
        rows.append(dict(ep=r.episode_index, y=int(r.outcome == "failure"), policy=r.policy, T=T,
                         acc=float(np.nanmax(acc)) if np.isfinite(acc).any() else 0.0, llmd=float(ll.max()),
                         stall=float(st.max()), elapsed=T / FPS))
    df = pd.DataFrame(rows)
    succ = df[df.y == 0].ep.to_numpy()
    cal = set(np.random.default_rng(SEED).permutation(np.sort(succ))[: len(succ) // 2].tolist())
    df["cal"] = df.ep.isin(cal)
    ev = df[~df.cal].reset_index(drop=True); cd = df[df.cal]
    ev["fused"] = np.maximum(avg_rank(ev.acc.to_numpy()), avg_rank(ev.llmd.to_numpy()))
    y = ev.y.to_numpy()
    res = {"n_eval": int(len(ev)), "n_fail": int(y.sum()), "n_succ_eval": int((y == 0).sum()), "n_cal": int(len(cd)),
           "calibration_episodes": sorted(int(x) for x in cal), "bootstrap": B, "seed": SEED, "stall_deg_s": deg_s,
           "labels": lab_p, "auroc": {}, "aucpr_exploratory": {}}
    for k in ["fused", "acc", "llmd", "stall", "elapsed"]:
        s = ev[k].to_numpy(float)
        res["auroc"][k] = [float(auroc(s[y == 0], s[y == 1]))] + boot_auc(y, s)
        res["aucpr_exploratory"][k] = aucpr(y, s)
    tau = {k: conformal_tau(cd[k].to_numpy(float)) for k in ["acc", "llmd"]}
    alarm = (ev.acc >= tau["acc"]) | (ev.llmd >= tau["llmd"])
    fp, tp = int(alarm[y == 0].sum()), int(alarm[y == 1].sum())
    det = []
    for r in ev[(ev.y == 1) & alarm].itertuples():
        t, acc, ll, T = traces[r.ep]
        hit = np.where((np.nan_to_num(acc, nan=-np.inf) >= tau["acc"]) | (ll >= tau["llmd"]))[0][0]
        det.append((T - t[hit]) / FPS)
    res["threshold"] = {"tau": tau, "fp": fp, "n_succ": int((y == 0).sum()), "fpr": fp / int((y == 0).sum()),
                        "fpr_wilson": wilson(fp, int((y == 0).sum())), "tp": tp, "n_fail": int(y.sum()),
                        "tpr_wilson": wilson(tp, int(y.sum())), "detect_s_before_end": det,
                        "detect_s_median": float(np.median(det)) if det else None, "missed": int(y.sum()) - tp}
    res["d2_fused_minus_stall"] = paired_delta(y, ev.fused.to_numpy(float), ev.stall.to_numpy(float))
    res["d3_fused_minus_elapsed"] = paired_delta(y, ev.fused.to_numpy(float), ev.elapsed.to_numpy(float))
    sub = ev[ev.policy.isin(SMOLVLA)]
    ys = sub.y.to_numpy()
    if 0 < ys.sum() < len(ys):
        res["exploratory_smolvla_family"] = {"n": int(len(sub)), "n_fail": int(ys.sum()),
                                             **{k: float(auroc(sub[k][ys == 0], sub[k][ys == 1])) for k in ["fused", "acc", "llmd", "stall", "elapsed"]}}
    res["per_policy_mean_scores_exploratory"] = ev.groupby(["policy", "y"])[["acc", "llmd"]].mean().round(4).reset_index().to_dict("records")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    ev.to_csv(Path(a.out).with_suffix(".csv"), index=False)
    print(json.dumps({k: res[k] for k in ["n_eval", "n_fail", "auroc", "d2_fused_minus_stall", "d3_fused_minus_elapsed"]}))
    print(json.dumps(res["threshold"])[:400])


if __name__ == "__main__":
    main()
