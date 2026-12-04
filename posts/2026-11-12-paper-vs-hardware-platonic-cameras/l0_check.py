import json
import sys
from pathlib import Path

d = json.loads((Path(__file__).resolve().parent / "expected" / "alignment.json").read_text())
fails = 0


def check(name, got, want, tol):
    global fails
    ok = abs(got - want) <= tol
    fails += not ok
    print(f"{'ok ' if ok else 'BAD'} {name}: {got:.4f} (want {want}, tol {tol})")


p, ci = d["point"], d["ci95"]
for key, want in (("a1_crop", 0.514), ("a2_top_topprime", 0.219), ("a3_top_wrist", 0.099), ("a4_Ptop_Pwrist", 0.255), ("a5_fdino", 0.076)):
    check(f"rung {key}, mutual 10-NN overlap (read from the post's ladder)", p[key], want, 0.0005)
    check(f"rung {key} lies inside its interval (1 = yes)", float(ci[key][0] <= p[key] <= ci[key][1]), 1, 0)
check("B1 quantity a3 - a1 (recomputed from the points)", p["a3_top_wrist"] - p["a1_crop"], p["B1_a3_minus_a1"], 1e-12)
check("B2 quantity a3 - a4 (recomputed)", p["a3_top_wrist"] - p["a4_Ptop_Pwrist"], p["B2_a3_minus_a4"], 1e-12)
check("O5 quantity a2 - a1 (recomputed)", p["a2_top_topprime"] - p["a1_crop"], p["O5_a2_minus_a1"], 1e-12)
check("B1 interval entirely below 0, the exploratory fail (1 = yes)", float(ci["B1_a3_minus_a1"][1] < 0), 1, 0)
check("B2 interval entirely below 0, the exploratory fail (1 = yes)", float(ci["B2_a3_minus_a4"][1] < 0), 1, 0)
voided = sorted(k for k, v in d["checks"].items() if "collapse" in v and v["collapse"]["eff_rank_frac"] < 0.1)
check("models with effective rank fraction under 0.1 (recomputed; post: 2)", len(voided), 2, 0)
check("those models are the void ones (1 = yes)", float(voided == sorted(d["void_models"])), 1, 0)
check("E_top_s3072 effective rank fraction (read)", d["checks"]["E_top_s3072"]["collapse"]["eff_rank_frac"], 0.084, 0.0005)
check("E_top_s3073 effective rank fraction (read)", d["checks"]["E_top_s3073"]["collapse"]["eff_rank_frac"], 0.082, 0.0005)
check("validation episodes", d["n_episodes"], 25, 0)
check("bootstrap resamples", d["n_boot"], 2000, 0)
print("embeddings are not published: the overlaps are read, not recomputed (rung values), the differences and the collapse test are recomputed")
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
