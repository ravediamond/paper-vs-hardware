import json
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


def leaves(d, prefix=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from leaves(v, f"{prefix}{k}.")
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from leaves(v, f"{prefix}{i}.")
    else:
        yield prefix[:-1], d


with tempfile.TemporaryDirectory() as tmp:
    subprocess.run(["python3", "-I", str(HERE / "scripts" / "analyze.py"), str(HERE / "data" / "study"), str(E / "timing.json"), tmp], check=True, stdout=subprocess.DEVNULL)
    got = dict(leaves(json.loads((Path(tmp) / "summary.json").read_text())))
    tables = (Path(tmp) / "tables.md").read_text()
want = dict(leaves(json.loads((E / "summary.json").read_text())))
bad = [k for k in want if got.get(k) != want[k]]
check("summary.json", not bad and set(got) == set(want), f"({len(want)} values recomputed from data/study/rows.jsonl and expected/timing.json, {len(bad)} differ)")
check("tables.md", tables == (HERE / "tables.md").read_text(), "(the post's tables, recomputed, equal tables.md)")
meta = json.loads((HERE / "data" / "study" / "meta.json").read_text())
check("20 episodes", len(meta["episodes"]) == 20)
check("delays 8, 12, 20", meta["delays"] == [8, 12, 20])
check("episode bootstrap: 2,000 resamples, seed 0 (scripts/metrics.py)", "B, SEED = 2000, 0" in (HERE / "scripts" / "metrics.py").read_text())
print("per-boundary rows in data/study/rows.jsonl are read: producing them needs the policy on the GPU (L1)")
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
