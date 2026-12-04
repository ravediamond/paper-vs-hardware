import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE / "expected"
fails = 0


def check(name, got, want, tol):
    global fails
    ok = abs(got - want) <= tol
    fails += not ok
    print(f"{'ok ' if ok else 'BAD'} {name}: {got:.6f} (want {want}, tol {tol})")


with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "result.json"
    subprocess.run(["python3", "-I", str(HERE / "scripts" / "analyze.py"), str(HERE / "data" / "entropy_error.npz"), str(out)], check=True, stdout=subprocess.DEVNULL)
    got = json.loads(out.read_text())
want = json.loads((E / "summary.json").read_text())
for key in ("partial_spearman", "spearman_entropy_error", "spearman_horizon_error", "spearman_horizon_entropy"):
    check(f"{key} recomputed from data/entropy_error.npz", got[key], want[key], 1e-12)
for i in (0, 1):
    check(f"ci95[{i}] recomputed", got["ci95"][i], want["ci95"][i], 1e-12)
for ep, v in want["per_episode_partial"].items():
    check(f"per-episode partial, episode {ep}", got["per_episode_partial"][ep], v, 1e-12)
check("chunks", got["n_chunks"], 68, 0)
check("chunk positions", got["n_cells"], 3144, 0)
check("episodes", got["n_episodes"], 10, 0)
check("partial Spearman (RESULT text: 0.046)", got["partial_spearman"], 0.046, 0.0005)
check("CI low (RESULT text: -0.016)", got["ci95"][0], -0.016, 0.0005)
check("CI high (RESULT text: 0.111)", got["ci95"][1], 0.111, 0.0005)
check("plain Spearman entropy vs error (RESULT text: 0.134)", got["spearman_entropy_error"], 0.134, 0.0005)
check("horizon vs error (RESULT text: 0.237)", got["spearman_horizon_error"], 0.237, 0.0005)
check("horizon vs entropy (RESULT text: 0.394)", got["spearman_horizon_entropy"], 0.394, 0.0005)
check("H1 fail: point below 0.3 (1 = yes)", float(got["partial_spearman"] < 0.3), 1, 0)
print("H1 recorded as", want["H1"])
print("L0", "PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
