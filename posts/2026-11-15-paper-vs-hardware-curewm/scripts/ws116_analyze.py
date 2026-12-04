"""WS-116 analysis (PROTOCOL §4, §6, O2): per monitor x class x step AUROC (perturbed vs clean, same anchors), detection
rate at tau (<= floor(n/20) clean anchors strictly above), 95 % episode-bootstrap CI (2,000, seed 0, tau recomputed),
pixel null, identity null, natural rows N, sanity bar, reading rule. Input: per-episode json from ws116_score_*.py.

  python3 scripts/ws116_analyze.py --monitor M1 --dir runs/WS-116/m1 --out projects/jepa-surprise-receptive-field/results [--c6]
"""
from __future__ import annotations

import argparse, glob, json
from pathlib import Path

import numpy as np

NAMES = {"c1": "1 displacement", "c2": "2 lighting", "c3": "3 camera jitter", "c4": "4 frozen camera", "c5": "5 wrong action",
         "c7p": "7+ timing (+)", "c7m": "7- timing (-)"}
B, SEED = 2000, 0


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    allv = np.concatenate([neg, pos]); order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv)); sv = allv[order]
    uniq, inv, cnt = np.unique(sv, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt); avg = csum - (cnt - 1) / 2.0
    ranks[order] = avg[inv]
    return float((ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


def tau_of(neg: np.ndarray) -> float:
    k = len(neg) // 20
    return float(np.sort(neg)[::-1][k]) if len(neg) > k else float(neg.min())


def metrics(neg, pos):
    t = tau_of(neg)
    return auroc(neg, pos), float((pos > t).mean()), t


def boot(groups_neg, groups_pos, rng_seed=SEED):
    """groups_*: list per episode of arrays. Resample episodes (unit) with replacement, tau recomputed."""
    rng = np.random.default_rng(rng_seed)
    n = len(groups_neg); out = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        neg = np.concatenate([groups_neg[j] for j in i]); pos = np.concatenate([groups_pos[j] for j in i])
        out.append(metrics(neg, pos)[:2])
    o = np.array(out)
    return np.percentile(o[:, 0], [2.5, 97.5]), np.percentile(o[:, 1], [2.5, 97.5])


def boot_nat(neg_eps, pos_eps):
    rng = np.random.default_rng(SEED); out = []
    for _ in range(B):
        neg = neg_eps[rng.integers(0, len(neg_eps), len(neg_eps))]; pos = pos_eps[rng.integers(0, len(pos_eps), len(pos_eps))]
        out.append(metrics(neg, pos)[:2])
    o = np.array(out)
    return np.percentile(o[:, 0], [2.5, 97.5]), np.percentile(o[:, 1], [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--monitor", required=True); ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--c6", action="store_true", help="C6 subsample: 10 anchors/episode, round(linspace(0, n-1, 10))")
    ap.add_argument("--tag", default="")
    ap.add_argument("--w1a-set", default="shared/gate/data/2026-10-19_w1_screening/w1a_summary.json")
    a = ap.parse_args()
    w1a = {e["episode_index"] for e in json.load(open(a.w1a_set))["episodes"]}
    eps = [json.load(open(f)) for f in sorted(glob.glob(f"{a.dir}/ep_*.json"))]

    def sel(r, key, kind, cond=None):
        v = np.array(r[kind][key], float)
        if cond and cond.startswith("c1"):  # class 1: only anchors where the pink bowl was displaced
            v = v[~np.array(r["c1_unapplied"][cond], bool)]
        n = len(v)
        if a.c6:
            v = v[np.unique(np.round(np.linspace(0, n - 1, 10)).astype(int))]
        return v

    succ = [r for r in eps if r["outcome"] == "success" and "ident" in r["scores"]]
    conds = [c for c in succ[0]["scores"] if c != "clean"]
    rows = []
    for kind in [k for k in ("scores", "pix") if succ[0].get(k)]:
        for c in conds:
            if c not in succ[0][kind]:
                continue
            ng = [sel(r, "clean", kind, c) for r in succ]; ps = [sel(r, c, kind, c) for r in succ]
            neg, pos = np.concatenate(ng), np.concatenate(ps)
            au, det, t = metrics(neg, pos); ca, cd = boot(ng, ps)
            cls = c.split("_")[0]; step = c.split("_")[1] if "_" in c else ""
            rows.append(dict(signal="monitor" if kind == "scores" else "pixel null", cond=c, cls=NAMES.get(cls, "identity null" if c == "ident" else "2 lighting"),
                             step=step, n_eps=len(succ), n_anchor=len(neg), auroc=au, auroc_lo=ca[0], auroc_hi=ca[1], det=det, det_lo=cd[0], det_hi=cd[1], tau=t))
    # natural class N: per-episode max over anchors
    nat = []
    allr = {r["episode"]: r for r in eps}
    pol = lambda r: r["policy"]
    sets = {"W1-A 8 failures vs 42 successes": lambda r: r["episode"] in w1a,
            "all 69: 25 failures vs 44 successes": lambda r: True,
            "smolvla_vlacpp*: failures vs successes": lambda r: str(pol(r)).startswith("smolvla_vlacpp")}
    for name, f in sets.items():
        sub = [r for r in eps if f(r)]
        s = np.array([sel(r, "clean", "scores").max() for r in sub if r["outcome"] == "success"])
        fl = np.array([sel(r, "clean", "scores").max() for r in sub if r["outcome"] == "failure"])
        if len(s) and len(fl):
            au, det, t = metrics(s, fl); ca, cd = boot_nat(s, fl)
            nat.append(dict(set=name, n_fail=len(fl), n_succ=len(s), auroc=au, auroc_lo=ca[0], auroc_hi=ca[1], det=det, det_lo=cd[0], det_hi=cd[1], tau=t))
    # sanity bar and reading rule
    m = [r for r in rows if r["signal"] == "monitor"]
    c5 = [r for r in m if r["cond"] == "c5_s2"][0]
    sanity = {"c5_step2_auroc": c5["auroc"], "pass": bool(c5["auroc"] >= 0.9)}
    reading = {}
    for cls in sorted({r["cond"].split("_")[0] for r in m if r["cond"] not in ("ident",)}):
        rs = sorted([r for r in m if r["cond"].split("_")[0] == cls or (cls == "c2" and r["cond"] in ("c2_warm", "c2_cool"))], key=lambda r: r["step"])
        steps = [r for r in rs if r["step"] in ("s1", "s2", "s3")]
        ok = [r["step"] for r in steps if r["auroc"] >= 0.8 and r["det"] >= 0.5]
        jn = [r["step"] for r in steps if r["auroc"] >= 0.8]
        reading[cls] = {"visible_from": ok[0] if ok else "not within the ladder", "ok_steps": ok, "just_noticeable_auroc_ge_0.8": jn[0] if jn else "not within the ladder"}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.monitor}{'_c6' if a.c6 else ''}{a.tag}"
    json.dump(dict(monitor=a.monitor, c6=a.c6, rows=rows, natural=nat, sanity=sanity, reading=reading), open(out / f"{tag}_table.json", "w"), indent=1)
    L = [f"# {tag}: AUROC (95 % CI) / detection rate at tau (95 % CI), perturbed vs clean anchors", "",
         "| signal | class | step | n anchors | AUROC | detection @ <=1/20 FA | tau |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['signal']} | {r['cls']} | {r['cond']} | {r['n_anchor']} | {r['auroc']:.3f} ({r['auroc_lo']:.2f}-{r['auroc_hi']:.2f}) | {r['det']:.3f} ({r['det_lo']:.2f}-{r['det_hi']:.2f}) | {r['tau']:.3f} |")
    L += ["", "| N set | failures | successes | AUROC | detection @ tau | tau |", "|---|---|---|---|---|---|"]
    for r in nat:
        L.append(f"| {r['set']} | {r['n_fail']} | {r['n_succ']} | {r['auroc']:.3f} ({r['auroc_lo']:.2f}-{r['auroc_hi']:.2f}) | {r['det']:.3f} ({r['det_lo']:.2f}-{r['det_hi']:.2f}) | {r['tau']:.3f} |")
    L += ["", f"Sanity (class 5 step 2 AUROC >= 0.9): {sanity['c5_step2_auroc']:.3f} -> {'PASS' if sanity['pass'] else 'FAIL'}", "",
          "| class | visible from (O2: AUROC>=0.8 and det>=0.5) | just-noticeable (AUROC>=0.8) |", "|---|---|---|"]
    for c, v in reading.items():
        L.append(f"| {NAMES.get(c, c)} | {v['visible_from']} | {v['just_noticeable_auroc_ge_0.8']} |")
    (out / f"{tag}_table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[-12:]))


if __name__ == "__main__":
    main()
