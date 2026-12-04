"""WS-251 scoring on the 69 rollouts: per-step MLP head (paper p.13 MLP: Linear-ReLU-Linear-Sigmoid, hidden 256, dropout 0.1,
Adam 1e-4, L2 1e-2, batch 512), leave-one-policy-out (folds.json), episode score = max_t s_t (paper eq 11), AUROC with
failure as the positive class, functional conformal threshold (paper eqs 14-18, alpha 0.10 as its real-robot setting) for BalAcc.
  python score.py --folds folds.json --feat lewm=DIR vjepa2=DIR dinov3=DIR --out results/scores.json [--epochs 300] [--episodes N]
  [--set armnetbench]: ArmnetBench folds, files epNNNN.npz, features kept fp16 in memory and normalised on the GPU (16 GB Orin)
Writes per-episode rows (score, label, policy, end, alarm) and the bar statistics (10,000 paired episode resamples, seed 0).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import auroc, balanced_accuracy  # noqa: E402

B, SEED, ALPHA, BAR_I1 = 10_000, 0, 0.10, 0.05


def load(d, ep, fmt="ep{:03d}.npz", dtype=np.float32):
    f = np.load(Path(d) / fmt.format(ep))
    z = f["z_clean"] if "z_clean" in f else f["z"]
    end = int(f["end"])
    return np.nan_to_num(z[:end].astype(dtype)), str(f["outcome"])


def train_head(X, y, epochs, seed):
    import torch, torch.nn as nn
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = nn.Sequential(nn.Linear((X[0] if isinstance(X, tuple) else X).shape[1], 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1)).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=1e-4, weight_decay=1e-2)
    big = isinstance(X, tuple)
    if big:  # (fp16 features, mu, sd): normalise on the device, no fp32 copy on the host
        X, mu, sd = X
        Xt = torch.tensor(X, device=dev).float().sub_(torch.tensor(mu, device=dev)).div_(torch.tensor(sd, device=dev))
    else:
        Xt = torch.tensor(X, device=dev)
    yt = torch.tensor(y, device=dev, dtype=torch.float32)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for idx in (perm.to(dev) if big else perm).split(512):  # same permutation; device index only on the large set
            loss = nn.functional.binary_cross_entropy_with_logits(m(Xt[idx]).squeeze(1), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return lambda Z: torch.sigmoid(m(torch.tensor(Z, device=dev))).squeeze(1).detach().cpu().numpy()


def pad(series, T):
    return np.stack([np.concatenate([s, np.full(T - len(s), s[-1])]) if len(s) < T else s[:T] for s in series])


def conformal(cal_series, alpha):
    """Paper eqs 14-17 on successful calibration rollouts; sigma_t = std over them (estimator not stated in the paper)."""
    T = max(len(s) for s in cal_series)
    S = pad(cal_series, T)
    mu, sd = S.mean(0), S.std(0) + 1e-6
    R = ((S - mu) / sd).max(1)
    q = np.quantile(R, min(1.0, np.ceil((len(R) + 1) * (1 - alpha)) / len(R)), method="higher")
    return lambda s: bool(np.any(s >= (mu + q * sd)[np.minimum(np.arange(len(s)), T - 1)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", required=True)
    ap.add_argument("--feat", nargs="+", required=True, help="name=DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--episodes", type=int, default=0, help="checks only: first N episodes per fold")
    ap.add_argument("--set", default="rollouts", choices=["rollouts", "armnetbench"])
    a = ap.parse_args()
    folds = json.load(open(a.folds))[a.set]
    big = a.set == "armnetbench"
    fmt, dt = ("ep{:04d}.npz", np.float16) if big else ("ep{:03d}.npz", np.float32)
    feats = dict(kv.split("=", 1) for kv in a.feat)
    rows = {}
    for name, d in feats.items():
        t0 = time.time()
        data = {ep: load(d, ep, fmt, dt) for p in folds for ep in folds[p]["episodes"][: a.episodes or None]}
        for k, (p, fo) in enumerate(sorted(folds.items())):
            test = [e for e in fo["episodes"] if e in data]
            rest = [e for e in data if e not in test]
            rng = np.random.default_rng(SEED + k)
            succ = [e for e in rest if data[e][1] == "success"]
            cal = set(rng.choice(succ, max(2, len(rest) // 8), replace=False).tolist())  # paper split train/val/cal 6:1:1 -> 1/8 cal
            tr = [e for e in rest if e not in cal]
            X = np.concatenate([data[e][0] for e in tr]); y = np.concatenate([np.full(len(data[e][0]), data[e][1] == "failure") for e in tr])
            if big:
                s1 = sum(c.astype(np.float64).sum(0) for c in np.array_split(X, 64))
                s2 = sum((c.astype(np.float64) ** 2).sum(0) for c in np.array_split(X, 64))
                mu = s1 / len(X); sd = (np.sqrt(np.maximum(s2 / len(X) - mu ** 2, 0)) + 1e-6).astype(np.float32); mu = mu.astype(np.float32)
                f = train_head((X, mu, sd), y.astype(np.float32), a.epochs, SEED + k)
            else:
                mu, sd = X.mean(0), X.std(0) + 1e-6
                f = train_head((X - mu) / sd, y.astype(np.float32), a.epochs, SEED + k)
            del X
            alarm = conformal([f((data[e][0] - mu) / sd) for e in sorted(cal)], ALPHA)
            for e in test:
                s = f((data[e][0] - mu) / sd)
                rows.setdefault(e, {"policy": p, "label_failure": int(data[e][1] == "failure"), "end": len(data[e][0])})
                rows[e][name] = float(s.max()); rows[e][name + "_alarm"] = int(alarm(s))
        print(f"{name}: {len(data)} episodes, {time.time() - t0:.0f}s", flush=True)

    eps = sorted(rows)
    y = np.array([rows[e]["label_failure"] for e in eps])
    S = {n: np.array([rows[e][n] for e in eps]) for n in list(feats) + ["end"]}
    rng = np.random.default_rng(SEED)
    boots = [i for i in (rng.integers(0, len(eps), len(eps)) for _ in range(B)) if 0 < y[i].sum() < len(i)]

    def au(n, i=slice(None)):
        return auroc(S[n][i][y[i] == 0], S[n][i][y[i] == 1])

    def ci(vals):
        lo, hi = np.percentile(vals, [2.5, 97.5]); return [float(lo), float(hi)]

    res = {"n_episodes": len(eps), "n_failure": int(y.sum()), "n_success": int(len(y) - y.sum()), "resamples_used": len(boots),
           "auroc": {n: [au(n)] + ci([au(n, i) for i in boots]) for n in S},
           "balanced_accuracy": {n: balanced_accuracy(y, [rows[e][n + "_alarm"] for e in eps]) for n in feats},
           "fpr_on_success": {n: float(np.mean([rows[e][n + "_alarm"] for e in eps if not rows[e]["label_failure"]])) for n in feats}}
    if {"lewm", "vjepa2"} <= set(feats):
        d = [au("vjepa2", i) - au("lewm", i) for i in boots]
        lo, hi = ci(d)
        res["I1"] = {"vjepa2_minus_lewm": au("vjepa2") - au("lewm"), "ci": [lo, hi], "bar": BAR_I1,
                     "verdict": "pass" if hi < BAR_I1 else "fail" if lo > BAR_I1 else "not proven"}
    res["I3"] = {}
    for n in feats:
        d = [au(n, i) - au("end", i) for i in boots]
        lo, hi = ci(d)
        res["I3"][n] = {"minus_elapsed": au(n) - au("end"), "ci": [lo, hi],
                        "reading": "above elapsed" if lo > 0 else "below elapsed" if hi < 0 else "not separated"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": res, "rows": {str(e): rows[e] for e in eps},
               "settings": {"alpha": ALPHA, "resamples": B, "seed": SEED, "epochs": a.epochs, "feat": feats}}, open(a.out, "w"), indent=1)
    print(json.dumps(res["auroc"]), flush=True)


if __name__ == "__main__":
    main()
