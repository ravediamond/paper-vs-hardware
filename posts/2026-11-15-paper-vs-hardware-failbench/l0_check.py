import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE / "expected"
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'ok ' if ok else 'BAD'} {name} {detail}")


with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "result.md"
    subprocess.run(["python3", "-I", str(HERE / "scripts" / "analyze.py"), str(HERE / "data"), str(out)], check=True, stdout=subprocess.DEVNULL)
    mine = out.read_text().splitlines()[1:]
published = (E / "RESULT.md").read_text().splitlines()[1:]
check("all", mine == published[: len(mine)], f"({len(mine)} lines of the three result tables recomputed from data/*/*_scores.csv equal expected/RESULT.md)")
pooled = "\n".join(mine[mine.index(next(line for line in mine if line.startswith("## pooled469"))):])
want = json.loads((E / "summary.json").read_text())


def cell(label, col):
    row = next(line for line in pooled.splitlines() if line.startswith(f"| {label} |"))
    return row.split("|")[col].strip()


check("pooled n", f"n={want['n']} " in pooled)
for key, label in (("rr8b_whole_ba", "rr8b/whole"), ("q8b_whole_ba", "q8b/whole"), ("rr8b_crop_ba", "rr8b/crop")):
    check(f"summary {key}", float(cell(label, 2)) == want[key], f"(table {cell(label, 2)}, summary {want[key]})")
check("summary elapsed_ba", f"= {want['elapsed_ba']:.3f}" in pooled)
c1 = next(line for line in pooled.splitlines() if line.startswith("| C1"))
c2 = next(line for line in pooled.splitlines() if line.startswith("| C2"))
check("summary C1 difference and interval", f"{want['c1_diff']:+.3f}" in c1 and f"[{want['c1_ci'][0]:.3f}, {want['c1_ci'][1]:.3f}]" in c1, c1.split("|")[2:4])
check("summary C2 difference and interval", f"{want['c2_diff']:+.3f}" in c2 and f"[{want['c2_ci'][0]:.3f}, {want['c2_ci'][1]:.3f}]" in c2, c2.split("|")[2:4])
check("elapsed bar is elapsed BA + 0.01", abs(want["elapsed_bar"] - (want["elapsed_ba"] + 0.01)) < 1e-9)
check("rr8b whole beats the elapsed bar (1 = yes)", want["rr8b_whole_ba"] > want["elapsed_bar"])
print("the 469 judge scores are read from data/; re-scoring needs the three judge models (L1)")
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
