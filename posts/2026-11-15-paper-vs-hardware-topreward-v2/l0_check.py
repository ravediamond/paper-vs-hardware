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


def close(name, got, want, tol):
    check(name, abs(got - want) <= tol, f"(got {got:.4f}, want {want}, tol {tol})")


def leaves(d, prefix=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from leaves(v, f"{prefix}{k}.")
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from leaves(v, f"{prefix}{i}.")
    else:
        yield prefix[:-1], d


S, D = HERE / "scripts", HERE / "data"
with tempfile.TemporaryDirectory() as tmp:
    f2, voc = Path(tmp) / "f2.json", Path(tmp) / "voc.json"
    subprocess.run(["python3", "-I", str(S / "f2.py"), "--s4", str(D / "own_4b.jsonl"), "--s8", str(D / "own_8b.jsonl"), "--labels", str(D / "rollout_labels.csv"), "--out", str(f2)], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["python3", "-I", str(S / "voc.py"), "--scores", str(D / "own_8b.jsonl"), "--labels", str(D / "rollout_labels.csv"), "--out", str(voc)], check=True, stdout=subprocess.DEVNULL)
    got_f2, got_voc = json.loads(f2.read_text()), json.loads(voc.read_text())
for tag, got, name in (("F2", got_f2, "f2.json"), ("F1", got_voc, "voc_8b.json")):
    want = dict(leaves(json.loads((E / name).read_text())))
    have = dict(leaves(got))
    bad = [k for k in want if have.get(k) != want[k]]
    check(f"{tag}: {name}", not bad and set(have) == set(want), f"({len(want)} values recomputed from data/, {len(bad)} differ)")
s = json.loads((E / "summary.json").read_text())
close("8B AUROC, success vs failure (69 rollouts)", got_f2["8b"]["s_succ"]["auroc"], s["auroc_8b"], 1e-12)
close("4B AUROC", got_f2["4b"]["s_succ"]["auroc"], s["auroc_4b"], 1e-12)
close("elapsed-time AUROC", got_f2["elapsed"]["auroc"], s["auroc_elapsed"], 1e-12)
close("4B minus 8B", got_f2["delta_4b_minus_8b"], s["delta_4b_minus_8b"], 1e-12)
close("F2 bar: 8B AUROC minus 0.05 (recomputed)", got_f2["8b"]["s_succ"]["auroc"] - 0.05, s["bar_auroc_4b"], 0.0005)
close("mean VOC of the 8B on 44 successes (RESULT text 0.453)", got_voc["voc_mean"], s["voc_8b_mean"], 0.0005)
check("F1 fails: mean VOC below the 0.80 bar", got_voc["voc_mean"] < s["voc_bar"])
check("F2 passes on the point estimate: 4B at least the bar AUROC", got_f2["4b"]["s_succ"]["auroc"] >= s["bar_auroc_4b"])
check("n = 69 rollouts, 44 successes", got_f2["n"] == s["n"] == 69 and got_f2["n_success"] == 44)
print("the per-prefix scores in data/own_8b.jsonl and own_4b.jsonl are read: producing them needs the Qwen3-VL models on the GPU (L1)")
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
