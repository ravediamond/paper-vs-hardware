"""§30 steps 3-7: inverse-dynamics probes on the latents of id_latents.py, exactly as fixed in
shared/gate/data/2026-10-24_inverse_dynamics/README.md (ridge with grouped-CV alpha, 2-layer MLP with early stopping).

    python id_probe.py --latents <dir> --out <results.json> [--mlp]
"""

import argparse
import json
from pathlib import Path

import numpy as np

ENCODERS = ("W1", "W1_random_init", "W2prime")
VIEWS = ("top", "wrist", "both")
KS = (1, 5, 15)
INPUTS = ("i", "ii", "iii", "iv", "v")
ALPHAS = (1e-2, 1e-1, 1, 10, 1e2, 1e3, 1e4)
STRIDE, SEED, N_BOOT, GRIP_THR = 2, 30, 2000, 5.0


def load_set(d):
    m = np.load(d / "meta.npz")
    eps = sorted({int(k[2:5]) for k in m.files})
    meta = {e: {k: m[f"ep{e:03d}_{k}"] for k in ("state", "action", "frame")} for e in eps}
    for e in eps:
        assert (np.diff(meta[e]["frame"]) == 1).all() and meta[e]["frame"][0] == 0, e
    lat = {}
    for enc in ENCODERS:
        z = np.load(d / f"{enc}.npz")
        lat[enc] = {e: {"top": z[f"ep{e:03d}_top"].astype(np.float32), "wrist": z[f"ep{e:03d}_wrist"].astype(np.float32)}
                    for e in eps}
        for e in eps:
            lat[enc][e]["both"] = np.concatenate([lat[enc][e]["top"], lat[enc][e]["wrist"]], 1)
    return eps, meta, lat


def anchors(meta, eps, ends):
    return [(e, t) for e in eps for t in range(0, ends[e] - max(KS), STRIDE)]


def build(anc, meta, Z, ends, k, which, rng):
    """Feature matrix for input `which` and gap k; also targets a_t and q_t."""
    rows, A, Q = [], [], []
    eps = sorted({e for e, _ in anc})
    for e, t in anc:
        z_t, z_k = Z[e][t], Z[e][t + k]
        q_t, q_k = meta[e]["state"][t], meta[e]["state"][t + k]
        if which == "i":
            x = z_t
        elif which == "ii":
            x = np.concatenate([z_t, z_k])
        elif which == "iii":
            others = [x2 for x2 in eps if x2 != e]
            e2 = others[rng.integers(len(others))]
            t2 = int(np.clip(round((t + k) / ends[e] * ends[e2]), 0, ends[e2] - 1))
            x = np.concatenate([z_t, Z[e2][t2]])
        elif which == "iv":
            x = np.concatenate([q_t, q_k])
        else:
            x = np.concatenate([q_t, q_k, z_t, z_k])
        rows.append(x.astype(np.float32)); A.append(meta[e]["action"][t]); Q.append(q_t)
    return np.stack(rows), np.stack(A).astype(np.float32), np.stack(Q).astype(np.float32)


def fit_ridge(X, Y, groups):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold

    mx, sx = X.mean(0), X.std(0) + 1e-6
    my, sy = Y.mean(0), Y.std(0) + 1e-6
    Xn, Yn = (X - mx) / sx, (Y - my) / sy
    best, ba = -np.inf, None
    for a in ALPHAS:
        sc = []
        for tr, va in GroupKFold(5).split(Xn, Yn, groups):
            p = Ridge(alpha=a).fit(Xn[tr], Yn[tr]).predict(Xn[va])
            sc.append(1 - ((p - Yn[va]) ** 2).sum(0).mean() / ((Yn[va] - Yn[va].mean(0)) ** 2).sum(0).mean())
        if np.mean(sc) > best:
            best, ba = np.mean(sc), a
    m = Ridge(alpha=ba).fit(Xn, Yn)
    return (lambda Xt: m.predict((Xt - mx) / sx) * sy + my), {"alpha": ba, "cv_r2": float(best)}


def fit_mlp(X, Y, groups):
    import torch

    rng = np.random.default_rng(SEED)
    ueps = np.unique(groups)
    hold = set(rng.choice(ueps, max(1, len(ueps) // 10), replace=False).tolist())
    va = np.isin(groups, list(hold)); tr = ~va
    mx, sx = X[tr].mean(0), X[tr].std(0) + 1e-6
    my, sy = Y[tr].mean(0), Y[tr].std(0) + 1e-6
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
    Xt, Yt, Xv, Yv = T((X[tr] - mx) / sx), T((Y[tr] - my) / sy), T((X[va] - mx) / sx), T((Y[va] - my) / sy)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, Y.shape[1])).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, state, bad, ep = np.inf, None, 0, 0
    for ep in range(200):
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(perm), 256):
            j = perm[i:i + 256]
            opt.zero_grad(); torch.nn.functional.mse_loss(net(Xt[j]), Yt[j]).backward(); opt.step()
        with torch.no_grad():
            v = torch.nn.functional.mse_loss(net(Xv), Yv).item()
        if v < best - 1e-6:
            best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 10:
                break
    net.load_state_dict(state)

    def pred(Xq):
        with torch.no_grad():
            return net(T((Xq - mx) / sx)).cpu().numpy() * sy + my
    return pred, {"epochs": ep + 1, "holdout_mse": best}


def per_episode_metrics(P_, A, Q, eps_of, sd):
    """Per test episode: per-joint R², normalised MAE, arm residual R², gripper accuracy (pooled within episode)."""
    out = {}
    for e in np.unique(eps_of):
        m = eps_of == e
        out[int(e)] = {"n": int(m.sum()), "pred": P_[m], "A": A[m], "Q": Q[m]}
    return out


def summarise(per_ep, sd, ep_list):
    """Pooled metrics over the given episodes (for bootstrap resamples, episodes may repeat)."""
    Pp = np.concatenate([per_ep[e]["pred"] for e in ep_list]); A = np.concatenate([per_ep[e]["A"] for e in ep_list])
    Q = np.concatenate([per_ep[e]["Q"] for e in ep_list])
    r2 = 1 - ((Pp - A) ** 2).sum(0) / (((A - A.mean(0)) ** 2).sum(0) + 1e-12)
    res = 1 - (((Pp - Q) - (A - Q))[:, :5] ** 2).sum(0) / ((((A - Q)[:, :5]) - (A - Q)[:, :5].mean(0)) ** 2).sum(0)
    grip = float(((Pp[:, 5] > GRIP_THR) == (A[:, 5] > GRIP_THR)).mean())
    nmae = np.abs(Pp - A).mean(0) / sd
    return {"r2": r2.tolist(), "nmae": nmae.tolist(), "arm_residual_r2": float(res.mean()), "gripper_acc": grip}


def boot(per_ep, sd, key, rng_seed=0, other=None):
    eps = sorted(per_ep)
    rng = np.random.default_rng(rng_seed)
    vals = []
    for _ in range(N_BOOT):
        pick = [eps[i] for i in rng.integers(0, len(eps), len(eps))]
        v = summarise(per_ep, sd, pick)[key]
        if other is not None:
            v = v - summarise(other, sd, pick)[key]
        vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latents", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mlp", action="store_true")
    a = ap.parse_args()
    data = {s: load_set(a.latents / s) for s in ("teleop_train", "teleop_val", "rollouts")}
    ends = {s: {e: len(d[1][e]["frame"]) for e in d[0]} for s, d in data.items()}
    anc = {s: anchors(d[1], d[0], ends[s]) for s, d in data.items()}
    sd = np.concatenate([m["action"] for m in data["teleop_train"][1].values()]).std(0) + 1e-9
    probes = [("ridge", fit_ridge)] + ([("mlp", fit_mlp)] if a.mlp else [])
    res = {"anchors": {s: len(v) for s, v in anc.items()}, "cells": {}}
    for enc in ENCODERS:
        for view in VIEWS:
            for k in KS:
                for pname, fit in probes:
                    cell = {}
                    per_ep_all = {}
                    for which in INPUTS:
                        if which == "iv" and (enc != ENCODERS[0] or view != VIEWS[0]):
                            per_ep_all["iv"] = res["cells"][f"{ENCODERS[0]}|{VIEWS[0]}|{k}|{pname}"]["_per_ep"]["iv"]
                            cell["iv"] = res["cells"][f"{ENCODERS[0]}|{VIEWS[0]}|{k}|{pname}"]["iv"]
                            continue
                        Z = lambda s: {e: data[s][2][enc][e][view] for e in data[s][0]}  # noqa: E731
                        Xtr, Atr, _ = build(anc["teleop_train"], data["teleop_train"][1], Z("teleop_train"), ends["teleop_train"],
                                            k, which, np.random.default_rng(SEED))
                        groups = np.array([e for e, _ in anc["teleop_train"]])
                        pred, info = fit(Xtr, Atr, groups)
                        cell[which] = {"fit": info}
                        per_ep_all[which] = {}
                        for s in ("teleop_val", "rollouts"):
                            X, A, Q = build(anc[s], data[s][1], Z(s), ends[s], k, which, np.random.default_rng(SEED))
                            eps_of = np.array([e for e, _ in anc[s]])
                            pe = per_episode_metrics(pred(X), A, Q, eps_of, sd)
                            per_ep_all[which][s] = pe
                            m = summarise(pe, sd, sorted(pe))
                            m["arm_ci95"] = boot(pe, sd, "arm_residual_r2"); m["gripper_ci95"] = boot(pe, sd, "gripper_acc")
                            cell[which][s] = m
                    # paired differences for the bar (and beside)
                    diffs = {}
                    for s in ("teleop_val", "rollouts"):
                        P_ = {w: per_ep_all[w][s] for w in INPUTS}
                        d = {}
                        for (x, y) in (("ii", "i"), ("ii", "iii"), ("v", "iv")):
                            d[f"arm_{x}-{y}"] = {"value": summarise(P_[x], sd, sorted(P_[x]))["arm_residual_r2"]
                                                 - summarise(P_[y], sd, sorted(P_[y]))["arm_residual_r2"],
                                                 "ci95": boot(P_[x], sd, "arm_residual_r2", other=P_[y])}
                        d["gripper_v-iv"] = {"value": summarise(P_["v"], sd, sorted(P_["v"]))["gripper_acc"]
                                             - summarise(P_["iv"], sd, sorted(P_["iv"]))["gripper_acc"],
                                             "ci95": boot(P_["v"], sd, "gripper_acc", other=P_["iv"])}
                        diffs[s] = d
                    cell["diffs"] = diffs
                    cell["_per_ep"] = per_ep_all
                    res["cells"][f"{enc}|{view}|{k}|{pname}"] = cell
                    v = cell["ii"]["teleop_val"]
                    print(enc, view, k, pname, "arm(ii)", round(v["arm_residual_r2"], 3), "grip(ii)", round(v["gripper_acc"], 3),
                          "ii-i", round(diffs["teleop_val"]["arm_ii-i"]["value"], 3), flush=True)
    # bar: primary cell W1 | both | k=5 | ridge on teleop val
    p = res["cells"]["W1|both|5|ridge"]["diffs"]["teleop_val"]
    r = res["cells"]["W1_random_init|both|5|ridge"]["diffs"]["teleop_val"]
    ii_iii = p["arm_ii-iii"]
    ii_max = min(p["arm_ii-i"]["value"], ii_iii["value"])                    # (ii) − max((i), (iii))
    ci_max_excl0 = min(p["arm_ii-i"]["ci95"][0], ii_iii["ci95"][0]) > 0
    v_iv_arm, v_iv_grip = p["arm_v-iv"], p["gripper_v-iv"]
    passes = (ii_max >= 0.10 and ci_max_excl0
              and ((v_iv_arm["value"] >= 0.02 and v_iv_arm["ci95"][0] > 0) or (v_iv_grip["value"] >= 0.05 and v_iv_grip["ci95"][0] > 0))
              and r["arm_ii-i"]["value"] < 0.5 * p["arm_ii-i"]["value"])
    fails = ((p["arm_ii-i"]["value"] < 0.03 or p["arm_ii-i"]["ci95"][0] <= 0 <= p["arm_ii-i"]["ci95"][1])
             and (v_iv_arm["ci95"][0] <= 0 <= v_iv_arm["ci95"][1]) and (v_iv_grip["ci95"][0] <= 0 <= v_iv_grip["ci95"][1]))
    res["bar"] = {"primary": "W1|both|5|ridge, teleop_val", "arm_ii_minus_max_i_iii": ii_max, "both_cis_exclude_0": ci_max_excl0,
                  "arm_v_minus_iv": v_iv_arm, "gripper_v_minus_iv": v_iv_grip,
                  "random_init_arm_ii_minus_i": r["arm_ii-i"]["value"], "w1_arm_ii_minus_i": p["arm_ii-i"]["value"],
                  "branch": "PASS" if passes else ("FAIL" if fails else "NOT PROVEN")}
    for c in res["cells"].values():
        c.pop("_per_ep", None)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["bar"], indent=1, default=float))


if __name__ == "__main__":
    main()
