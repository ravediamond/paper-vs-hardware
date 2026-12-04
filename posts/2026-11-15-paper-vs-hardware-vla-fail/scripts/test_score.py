"""Hand-computed examples (PROTOCOL section 6). python3 projects/vla-fail/test_score.py"""
import numpy as np
from score import acc_trace, conformal_tau, stall_trace, avg_rank

H = 50
c0 = np.zeros((H, 6)); c1 = np.zeros((H, 6))
c1[:, 0] = np.linspace(0, 2, H)          # joint 0 of the new chunk ramps 0..2; its prefix s=1..40 spans 2*39/49
c1[:, 1] = 1.0                           # joint 1 offset by 1 everywhere, range 0 -> v = v_min = 0.01
# joint 0: mean |0 - ramp_i| / range over i=1..40; joint 1: |0-1|/0.01 = 100; joints 2..5: 0
ramp = np.linspace(0, 2, H)[:40]; rng0 = ramp.max() - ramp.min()
want = (np.mean(np.abs(ramp)) / rng0 + 100.0) / 6
got = acc_trace(np.stack([c0, c1]))
assert np.isnan(got[0]) and abs(got[1] - want) < 1e-9, (got, want)
got3 = acc_trace(np.stack([c0, c1, c1]))  # third raw: prev suffix c1[10:50] vs c1[:40]
raw3 = (np.mean(np.abs(np.linspace(0, 2, H)[10:] - ramp)) / rng0 + 0.0) / 6
assert abs(got3[2] - (0.9 * want + 0.1 * raw3)) < 1e-9
assert conformal_tau(np.arange(22.0)) == 21.0 and conformal_tau(np.arange(10.0)) == np.inf  # ceil(11*0.95)=11 > 10
assert conformal_tau(np.arange(18.0)) == np.inf  # ceil(19*0.95)=19 > 18
s = np.zeros((60, 6)); s[:30, 0] = np.arange(30) * 10.0
tr = stall_trace(s, 0.0)
assert tr[29] == 0 and abs(tr[-1] - 22 / 30) < 1e-9  # 15-frame median: frames 1..30 move, last moving median at frame 37
assert list(avg_rank([3, 1, 1])) == [1.0, 0.5, 0.5]
print("ok: ACC eq.4-6, conformal tau, stall rule, average ranks", round(want, 4))
