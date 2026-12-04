"""WS-243 step 3: per-line Spearman rho (hold-out error vs pooled-budget success), bootstrap CI over checkpoints,
episode-count baseline, A1/A2 readout. usage: analyze.py OUT_MD ERR_CSV [ERR_CSV ...]
Owner decision 2026-11-12: per-checkpoint success = the pooled per-budget rate (paper_success.csv, 2610.37170 Table 6)."""
import csv, re, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import spearman, spearman_ci

PAPER = {"ACT": -0.88, "pi05_expert": -0.55, "SmolVLA": -0.68, "DP_trimmed": -0.48, "DP_untrimmed": -0.23}
succ = {(r["line"], int(r["budget"])): int(r["successes"]) / int(r["episodes"]) for r in csv.DictReader(open(Path(__file__).resolve().parent.parent / "data" / "paper_success.csv"))}


def line_of(repo):
    n = repo.split("/")[1]
    if n.startswith("so101ball_act_S"): return "ACT"
    if n.startswith("so101ball_smolvla_S"): return "SmolVLA"
    if n.startswith("so101ball_diffusion_trimmed_S"): return "DP_trimmed"
    if n.startswith("so101ball_diffusion_S"): return "DP_untrimmed"
    if n.startswith("so101ball_pi05expert_S") or n.startswith("so101ball_pi05expertema_S"): return "pi05_expert"
    return None


rows = []
for f in sys.argv[2:]:
    for r in csv.DictReader(open(f)):
        l = line_of(r["repo"]); b = int(re.search(r"_S(\d+)", r["repo"]).group(1))
        if l: rows.append((l, b, r["repo"], float(r["mae"])))
out = ["| line | n ckpts | rho (ours) | 95% CI | paper rho | diff | within 0.10 | baseline rho(budget, success) |", "|---|---|---|---|---|---|---|---|"]
res = {}
for l in PAPER:
    d = [x for x in rows if x[0] == l]
    if len(d) < 5: out.append(f"| {l} | {len(d)} | not scored | | {PAPER[l]} | | not tested | |"); continue
    e = np.array([x[3] for x in d]); s = np.array([succ[(l, x[1])] for x in d]); bud = np.array([x[1] for x in d], float)
    rho, lo, hi = spearman_ci(e, s); base = spearman(bud, s)
    res[l] = rho
    out.append(f"| {l} | {len(d)} | {rho:+.2f} | {lo:+.2f} to {hi:+.2f} | {PAPER[l]:+.2f} | {rho - PAPER[l]:+.2f} | {'yes' if abs(rho - PAPER[l]) <= 0.10 else 'no'} | {base:+.2f} |")
open(sys.argv[1], "w").write("\n".join(out) + "\n")
print("\n".join(out))
