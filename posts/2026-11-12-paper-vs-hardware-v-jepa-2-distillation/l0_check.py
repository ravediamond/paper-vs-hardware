import json
import statistics
import sys
from pathlib import Path

E = Path(__file__).resolve().parent / "expected"
b1, b2, ref = (json.loads((E / f).read_text()) for f in ("b1.json", "b2.json", "teacher_reference.json"))
fails = 0


def check(name, got, want, tol):
    global fails
    ok = abs(got - want) <= tol
    fails += not ok
    print(f"{'ok ' if ok else 'BAD'} {name}: {got:.6f} (want {want}, tol {tol})")


for pair, v in b1["pairs"].items():
    a, b = pair.split("_minus_")
    check(f"{pair}: difference of the two terms (recomputed)", b1["terms"][a] - b1["terms"][b], v["point"], 1e-5)
    check(f"{pair}: point lies inside its interval (1 = yes)", float(v["ci95"][0] <= v["point"] <= v["ci95"][1]), 1, 0)
pair = b1["pairs"]
check("D1_best beats W1: interval lower bound above 0 (1 = yes)", float(pair["D1_best_minus_W1"]["ci95"][0] > 0), 1, 0)
check("D1_best beats the random-teacher student: lower bound above 0 (post: not met, 0 = no)", float(pair["D1_best_minus_RT_best"]["ci95"][0] > 0), 0, 0)
check("B1 met (recorded 0 = not met)", float(b1["B1_decision_row_best"]["B1_met"]), 0, 0)
w1 = b1["w1_rows_across_instances"]["W1"]
check("W1 term differs between the two rented GPUs by, README 0.0004", abs(w1["term_d1_instance"] - w1["term_rt_instance"]), 0.0004, 0.00005)
check("V-JEPA 2 teacher term (README 1.6510)", ref["terms"]["VJEPA2"], 1.6510, 0.00005)
for key in ("W1_fp32", "D1_student_fp32", "W1_fp16", "D1_student_fp16"):
    check(f"{key} ms is the median of its 5 repetitions (recomputed)", statistics.median(b2[f"{key}_reps"]), b2[f"{key}_ms"], 1e-9)
check("B2 ratio fp32 (recomputed)", b2["D1_student_fp32_ms"] / b2["W1_fp32_ms"], b2["ratio_fp32"], 1e-9)
check("B2 ratio fp16 (recomputed)", b2["D1_student_fp16_ms"] / b2["W1_fp16_ms"], b2["ratio_fp16"], 1e-9)
check("B2 met: both ratios at most 2 (1 = yes)", float(max(b2["ratio_fp32"], b2["ratio_fp16"]) <= 2), 1, 0)
check("validation episodes", b1["val_episodes"], 25, 0)
print("terms and rows are read from d1.json, rt.json and b1.json; the per-anchor predictions are not published, so the terms are not recomputed")
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
