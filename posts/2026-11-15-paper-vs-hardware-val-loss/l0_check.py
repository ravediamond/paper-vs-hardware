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


files = [str(HERE / "data" / f"err_{n}.csv") for n in ("act", "smolvla", "dp_trim", "dp_untrim", "pi05")]
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "rho.md"
    subprocess.run(["python3", "-I", str(HERE / "scripts" / "analyze.py"), str(out)] + files, check=True, stdout=subprocess.DEVNULL)
    table = out.read_text()
check("rho_all.md", table == (E / "rho_all.md").read_text(), "(the per-line table recomputed from the five error files, 2,000 bootstrap resamples over checkpoints, equals expected/rho_all.md)")
rows = {}
for line in table.splitlines()[2:]:
    cells = [c.strip() for c in line.strip("|").split("|")]
    rows[cells[0]] = cells
summary = json.loads((E / "summary.json").read_text())
names = {"act": "ACT", "smolvla": "SmolVLA", "dp_trim": "DP_trimmed", "dp_untrim": "DP_untrimmed", "pi05": "pi05_expert"}
for key, name in names.items():
    s, c = summary[key], rows[name]
    check(f"{name}: rho, paper rho, gap, checkpoints", float(c[2]) == s["rho"] and float(c[4]) == s["paper_rho"] and int(c[1]) == s["n_ckpts"] and abs(abs(float(c[5])) - s["gap"]) < 0.0051, f"(table {c[1:6]}, summary {s})")
within = sum(c[6] == "yes" for c in rows.values())
check("lines within 0.10 of the paper", within == summary["lines_within"] == 3, f"({within} of {len(rows)})")
check("five lines", len(rows) == summary["lines"] == 5)
check("training-budget rank alone correlates positively with success in every line (RESULT text)", all(float(c[7]) > 0 for c in rows.values()))
print("hold-out errors in data/err_*.csv are read: producing them needs the released checkpoints (L1)")
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
