"""WS-110 gap 5 decision rows (GAP5_PROTOCOL.md §5): paired by-episode T − W on the G1b term and the §30 term.

G1b: per-anchor distances from g1_suite.py --dump-dist (teacher and W1, same anchors and chunks: build_chunks seed 0);
top-1 = true chunk strictly lowest of 8 (ties against), d = 30, H = d; the action-only floor is model-free and the same
per anchor for both rows (g1_diag.py), so it cancels in T − W. Bootstrap: 2,000 episode resamples, seed 0, accuracy
pooled over the resampled episodes' anchors (g1b_range.cells_from), the same resample applied to both rows.
§30: id_probe.py's build / fit_ridge / summarise, cell both, k = 5, ridge, fit on teleop train, teleop val;
term = arm (ii) − max((i), (iii)), max inside each resample; the same resample for T and W (id_probe.boot, seed 0).

    python gap5_compare.py --g1 <dir with dist_teacher.npz, dist_w1.npz> --id30 <latents dir> --teacher-id30 <dir> --out <json>
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vla-jepa-world-model" / "wm_train"))
sys.path.insert(1, str(Path(__file__).resolve().parent))  # on a vast instance id_probe.py sits next to this file
import id_probe as I  # noqa: E402

N_BOOT, D = 2000, 30


def g1b(g1: Path) -> dict:
    T, W = np.load(g1 / "dist_teacher.npz"), np.load(g1 / "dist_w1.npz")
    assert (T["episode"] == W["episode"]).all() and (T["t"] == W["t"]).all(), "anchors differ"
    eps = T["episode"]
    uniq = np.unique(eps)
    hit = {n: ((z[f"d{D}_Hd"][:, 1:] <= z[f"d{D}_Hd"][:, :1]).sum(1) == 0).astype(float) for n, z in (("T", T), ("W", W))}
    per = {n: np.stack([[h[eps == u].sum(), (eps == u).sum()] for u in uniq]) for n, h in hit.items()}
    rng = np.random.default_rng(0)
    diff = []
    for _ in range(N_BOOT):
        pick = rng.integers(len(uniq), size=len(uniq))
        a, b = per["T"][pick].sum(0), per["W"][pick].sum(0)
        diff.append(a[0] / a[1] - b[0] / b[1])
    return {"anchors": int(len(eps)), "episodes": int(len(uniq)), "T_top1": float(hit["T"].mean()), "W_top1": float(hit["W"].mean()),
            "T_minus_W": float(hit["T"].mean() - hit["W"].mean()),
            "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}


PAIRS = (("VJEPA2", "W1"), ("VJEPA2", "W1_random_init"), ("W1", "W1_random_init"))


def pooled_pairs(per: dict, sd) -> dict:
    """Pooled §30 term differences, one paired episode bootstrap (seed 0) shared by all pairs: the gap-5 CI for each pair."""
    eps = sorted(per["W1"]["ii"])
    term = lambda enc, pick: (lambda a: a["ii"] - max(a["i"], a["iii"]))(  # noqa: E731
        {w: I.summarise(per[enc][w], sd, pick)["arm_residual_r2"] for w in ("i", "ii", "iii")})
    rng = np.random.default_rng(0)
    diff = {p: [] for p in PAIRS}
    for _ in range(N_BOOT):
        pick = [eps[i] for i in rng.integers(0, len(eps), len(eps))]
        t = {enc: term(enc, pick) for enc in ("W1", "W1_random_init", "VJEPA2")}
        for a, b in PAIRS:
            diff[(a, b)].append(t[a] - t[b])
    return {f"{a}_minus_{b}": {"point": term(a, eps) - term(b, eps),
                               "ci95": [float(np.percentile(diff[(a, b)], 2.5)), float(np.percentile(diff[(a, b)], 97.5))]}
            for a, b in PAIRS}


def per_from_preds(path: Path) -> tuple:
    """Rebuild the per-episode dict of id_probe.per_episode_metrics from a --preds file (Orin-side check of the pooled pairs)."""
    z = np.load(path)
    per = {}
    for k in z.files:
        if k.endswith("__episode"):
            enc, w, _ = k.split("__")
            ep = z[k]
            per.setdefault(enc, {})[w] = {int(e): {"n": int((ep == e).sum()), **{f: z[f"{enc}__{w}__{f}"][ep == e] for f in ("pred", "A", "Q")}}
                                          for e in np.unique(ep)}
    return per, z["sd"]


def s30(id30: Path, teacher: Path, rows: Path = None, preds: Path = None) -> dict:
    I.ENCODERS = ("W1", "W1_random_init")                          # random-init W1 = the floor row (owner F8), reported
    data = {s: I.load_set(id30 / s) for s in ("teleop_train", "teleop_val")}
    for s in data:                                                   # add the teacher row on the same frames
        z = np.load(teacher / s / "VJEPA2.npz")
        eps, meta, lat = data[s]
        lat["VJEPA2"] = {}
        for e in eps:
            top, wr = z[f"ep{e:03d}_top"].astype(np.float32), z[f"ep{e:03d}_wrist"].astype(np.float32)
            assert len(top) == len(meta[e]["frame"]), (s, e, len(top), len(meta[e]["frame"]))
            lat["VJEPA2"][e] = {"top": top, "wrist": wr, "both": np.concatenate([top, wr], 1)}
    ends = {s: {e: len(d[1][e]["frame"]) for e in d[0]} for s, d in data.items()}
    anc = {s: I.anchors(d[1], d[0], ends[s]) for s, d in data.items()}
    sd = np.concatenate([m["action"] for m in data["teleop_train"][1].values()]).std(0) + 1e-9
    groups = np.array([e for e, _ in anc["teleop_train"]])
    k, out, per = 5, {}, {}
    for enc in ("W1", "W1_random_init", "VJEPA2"):
        per[enc] = {}
        for which in ("i", "ii", "iii", "iv", "v"):
            if enc != "W1" and which in ("iv", "v"):
                continue
            Z = lambda s: {e: data[s][2][enc][e]["both"] for e in data[s][0]}  # noqa: E731
            Xtr, Atr, _ = I.build(anc["teleop_train"], data["teleop_train"][1], Z("teleop_train"), ends["teleop_train"], k, which,
                                  np.random.default_rng(I.SEED))
            pred, _ = I.fit_ridge(Xtr, Atr, groups)
            X, A, Q = I.build(anc["teleop_val"], data["teleop_val"][1], Z("teleop_val"), ends["teleop_val"], k, which,
                              np.random.default_rng(I.SEED))
            per[enc][which] = I.per_episode_metrics(pred(X), A, Q, np.array([e for e, _ in anc["teleop_val"]]), sd)
        arm = {w: I.summarise(p, sd, sorted(p))["arm_residual_r2"] for w, p in per[enc].items()}
        out[enc] = {"arm": arm, "term": arm["ii"] - max(arm["i"], arm["iii"])}
    out["W1"]["check_v_minus_iv"] = out["W1"]["arm"]["v"] - out["W1"]["arm"]["iv"]   # §6: EXPERIMENTS line 128 says +0.007
    eps = sorted(per["W1"]["ii"])
    if rows:                                                         # per-episode rows: arm residual R² of each episode alone
        with open(rows, "w") as f:
            f.write("encoder,input,episode,n,arm_residual_r2\n")
            for enc, p in per.items():
                for w, pe in p.items():
                    for e in sorted(pe):
                        f.write(f"{enc},{w},{e},{pe[e]['n']},{I.summarise(pe, sd, [e])['arm_residual_r2']:.6f}\n")
    if preds:                                                        # per-anchor predictions (rows, not latents): pooled rerun
        np.savez_compressed(preds, sd=sd, **{f"{enc}__{w}__{f}": np.concatenate([pe[e][f] for e in sorted(pe)]) if f != "episode" else
                                             np.concatenate([np.full(pe[e]["n"], e) for e in sorted(pe)])
                                             for enc, p in per.items() for w, pe in p.items() for f in ("pred", "A", "Q", "episode")})
    pooled = pooled_pairs(per, sd)
    out["T_minus_W"], out["ci95"] = pooled["VJEPA2_minus_W1"]["point"], pooled["VJEPA2_minus_W1"]["ci95"]
    out["pooled_pairs"] = pooled
    out["val_episodes"] = len(eps)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--g1", type=Path, required=True)
    ap.add_argument("--id30", type=Path)
    ap.add_argument("--teacher-id30", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rows", type=Path, help="per-episode §30 rows (csv)")
    ap.add_argument("--preds", type=Path, help="per-anchor §30 predictions (npz): pred, A, Q, episode per encoder x input")
    a = ap.parse_args()
    res = {"protocol": "projects/jepa-distill-edge/GAP5_PROTOCOL.md", "g1b_d30": g1b(a.g1)}
    print("G1b", json.dumps(res["g1b_d30"]), flush=True)
    g = res["g1b_d30"]
    if a.id30 is None or a.teacher_id30 is None:
        res["s30_both_k5_ridge"] = "not run: id30 lost with the instance"
        beats = {"g1b": g["ci95"][0] > 0, "s30": None}
        res["decision"] = {"beats": beats, "branch": "G1b beats: route open" if beats["g1b"] else "G1b does not beat: s30 not run"}
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps(res["decision"]))
        return
    res["s30_both_k5_ridge"] = s30(a.id30, a.teacher_id30, a.rows, a.preds)
    s = res["s30_both_k5_ridge"]
    beats = {"g1b": g["ci95"][0] > 0, "s30": s["ci95"][0] > 0}
    res["decision"] = {"beats": beats, "branch": "PASS" if any(beats.values()) else "FAIL"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"s30": {k: s[k] for k in ("T_minus_W", "ci95")}, "W1_check_v_minus_iv": s["W1"]["check_v_minus_iv"],
                      "decision": res["decision"]}, default=float))


if __name__ == "__main__":
    main()
