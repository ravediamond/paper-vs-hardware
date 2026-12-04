import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "scripts"))
from metrics import auroc, balanced_accuracy

B, SEED, BAR_I1 = 10_000, 0, 0.05
fails = 0


def check(name, got, want, tol=1e-12):
    global fails
    ok = abs(got - want) <= tol
    fails += not ok
    print(f"{'ok ' if ok else 'BAD'} {name}: {got:.6f} (want {want:.6f}, tol {tol})")


def statistics(rows, feats):
    eps = sorted(rows, key=int)
    y = np.array([rows[e]["label_failure"] for e in eps])
    S = {n: np.array([rows[e][n] for e in eps]) for n in list(feats) + ["end"]}
    rng = np.random.default_rng(SEED)
    boots = [i for i in (rng.integers(0, len(eps), len(eps)) for _ in range(B)) if 0 < y[i].sum() < len(i)]

    def au(n, i=slice(None)):
        return auroc(S[n][i][y[i] == 0], S[n][i][y[i] == 1])

    def ci(vals):
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [float(lo), float(hi)]

    res = {"resamples_used": len(boots), "auroc": {n: [au(n)] + ci([au(n, i) for i in boots]) for n in S}}
    res["balanced_accuracy"] = {n: balanced_accuracy(y, [rows[e][n + "_alarm"] for e in eps]) for n in feats}
    res["fpr_on_success"] = {n: float(np.mean([rows[e][n + "_alarm"] for e in eps if not rows[e]["label_failure"]])) for n in feats}
    res["I3"] = {}
    for n in feats:
        lo, hi = ci([au(n, i) - au("end", i) for i in boots])
        res["I3"][n] = {"minus_elapsed": au(n) - au("end"), "ci": [lo, hi]}
    if {"lewm", "vjepa2"} <= set(feats):
        lo, hi = ci([au("vjepa2", i) - au("lewm", i) for i in boots])
        res["I1"] = {"vjepa2_minus_lewm": au("vjepa2") - au("lewm"), "ci": [lo, hi]}
    return res


def compare(tag, got, want):
    check(f"{tag}: resamples used", got["resamples_used"], want["resamples_used"], 0)
    for n, v in want["auroc"].items():
        for j, label in enumerate(("AUROC", "CI low", "CI high")):
            check(f"{tag}: {n} {label}", got["auroc"][n][j], v[j])
    for n, v in want["balanced_accuracy"].items():
        check(f"{tag}: {n} balanced accuracy", got["balanced_accuracy"][n], v)
        check(f"{tag}: {n} false-alarm rate on successes", got["fpr_on_success"][n], want["fpr_on_success"][n])
    for n, v in want["I3"].items():
        check(f"{tag}: {n} minus elapsed time", got["I3"][n]["minus_elapsed"], v["minus_elapsed"])
        check(f"{tag}: {n} minus elapsed, CI low", got["I3"][n]["ci"][0], v["ci"][0])
        check(f"{tag}: {n} minus elapsed, CI high", got["I3"][n]["ci"][1], v["ci"][1])
    if "I1" in want:
        check(f"{tag}: I1 V-JEPA 2 minus LeWM", got["I1"]["vjepa2_minus_lewm"], want["I1"]["vjepa2_minus_lewm"])
        check(f"{tag}: I1 CI low", got["I1"]["ci"][0], want["I1"]["ci"][0])
        check(f"{tag}: I1 CI high", got["I1"]["ci"][1], want["I1"]["ci"][1])


published = json.loads((HERE / "expected" / "summary.json").read_text())
rollouts = json.loads((HERE / "data" / "rollout_scores.json").read_text())["rows"]
compare("69 rollouts", statistics(rollouts, ("lewm", "vjepa2", "dinov3")), published["summary"])
armnet = json.loads((HERE / "expected" / "armnet_scores.json").read_text())
compare("2,099 ArmnetBench rollouts", statistics(armnet["rows"], ("lewm", "dinov3")), armnet["summary"])
check("I1 bar: V-JEPA 2 minus LeWM interval spans the 0.05 bar (not proven; 1 = yes)", float(published["summary"]["I1"]["ci"][0] < BAR_I1 < published["summary"]["I1"]["ci"][1]), 1, 0)
print("per-episode alarm scores are read from the rows; the head training and the features need the GPU (L1)")
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
