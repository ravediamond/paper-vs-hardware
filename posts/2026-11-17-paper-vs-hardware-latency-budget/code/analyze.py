"""analyze.py -> results/verdict.json, results/plot_success_vs_steps.png, results/plot_paired_drop.png. Bars from PROTOCOL.md sections 4-6b."""
import json, math, itertools, collections
import numpy as np
from scipy.stats import binomtest
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys
from pathlib import Path
R = str(Path(__file__).resolve().parent.parent / 'expected') + '/'
OUT = sys.argv[1] + '/'
rows = [json.loads(l) for l in open(R + 'rows.jsonl')]
S = collections.defaultdict(dict); T = collections.defaultdict(dict); C = collections.defaultdict(dict)
for r in rows:
    S[(r['row'], r['cond'])][r['seed']] = int(r['success']); C[(r['row'], r['cond'])][r['seed']] = r['max_reward']
    if r['success']: T[(r['row'], r['cond'])][r['seed']] = r['tts_s']
seeds = list(range(1000, 1050)); core = ['R10', 'R25', 'R100']
def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z*z/n; c = (p + z*z/(2*n)) / den; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return [100*(c-h), 100*(c+h)]
V = {'rows': {}, 'latency': {}}
for row in core:
    V['latency'][row] = json.load(open(R + f'latency_{row}.json'))
    for cond in ('frozen', 'real'):
        s = [S[(row, cond)][x] for x in seeds]; t = list(T[(row, cond)].values())
        V['rows'][f'{row}_{cond}'] = dict(k=sum(s), n=50, pct=2*sum(s), wilson=wilson(sum(s), 50),
            mean_max_cov=float(np.mean([C[(row, cond)][x] for x in seeds])),
            tts_median=float(np.median(t)) if t else None, tts_mean=float(np.mean(t)) if t else None, d=[r['d'] for r in rows if r['row']==row and r['cond']==cond][0])
def order(cond): return sorted(core, key=lambda r: -V['rows'][f'{r}_{cond}']['k'])
V['order'] = {c: order(c) for c in ('frozen', 'real')}
def mcn(a, b, cond):
    x = [S[(a, cond)][s] for s in seeds]; y = [S[(b, cond)][s] for s in seeds]
    n10 = sum(1 for i, j in zip(x, y) if i and not j); n01 = sum(1 for i, j in zip(x, y) if j and not i)
    return dict(a_only=n10, b_only=n01, p=(1.0 if n10+n01 == 0 else binomtest(n10, n10+n01, 0.5).pvalue))
V['pairs'] = {}; rev = []
for a, b in itertools.combinations(core, 2):
    ka, kb = V['rows'][f'{a}_frozen']['k'] - V['rows'][f'{b}_frozen']['k'], V['rows'][f'{a}_real']['k'] - V['rows'][f'{b}_real']['k']
    reversed_ = ka*kb < 0
    V['pairs'][f'{a}_vs_{b}'] = dict(frozen_diff_pts=2*ka, real_diff_pts=2*kb, reversed=reversed_, mcnemar_frozen=mcn(a, b, 'frozen'), mcnemar_real=mcn(a, b, 'real'))
    if reversed_: rev.append((a, b))
sig = [p for p in rev if abs(V['pairs'][f'{p[0]}_vs_{p[1]}']['real_diff_pts']) >= 10 and V['pairs'][f'{p[0]}_vs_{p[1]}']['mcnemar_real']['p'] < 0.05]
V['L1'] = dict(reversed_pairs=rev, reversed_significant=sig, verdict=('pass' if sig else 'order changed, not shown at n = 50' if rev else 'rankings held on this rig'))
rng = np.random.default_rng(0); L2 = {}
for row in core:
    d = np.array([S[(row, 'real')][s] - S[(row, 'frozen')][s] for s in seeds])
    bs = [d[rng.integers(0, 50, 50)].mean() for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5]); pt = 100*d.mean()
    L2[row] = dict(point_pts=pt, ci_pts=[100*lo, 100*hi], label=bool(pt <= -15 and hi < 0))
V['L2'] = L2; V['L2_verdict'] = 'latency matters on the Orin' if any(v['label'] for v in L2.values()) else 'no row meets the bar'
steps = {'R10': 10, 'R25': 25, 'R100': 100}
ex = [r for r in rows if r['row'] == 'R100D']
if ex:
    k = sum(int(r['success']) for r in ex); V['exploratory_R100D_frozen'] = dict(n=len(ex), k=k, pct=100*k/len(ex))
json.dump(V, open(OUT + 'verdict.json', 'w'), indent=1, default=float)
fig, ax = plt.subplots(figsize=(5, 3.5))
for cond, col in (('frozen', '#1f77b4'), ('real', '#d95f02')):
    y = [V['rows'][f'{r}_{cond}']['pct'] for r in core]; w = [V['rows'][f'{r}_{cond}']['wilson'] for r in core]
    ax.errorbar([steps[r] for r in core], y, yerr=[[a-l for a, (l, h) in zip(y, w)], [h-a for a, (l, h) in zip(y, w)]], marker='o', color=col, label={'frozen': 'Frozen world', 'real': 'Real-time world'}[cond], capsize=3)
ax.set_xscale('log'); ax.set_xticks([10, 25, 100]); ax.set_xticklabels(['10', '25', '100']); ax.set_xlabel('Denoising steps'); ax.set_ylabel('Success (%)'); ax.set_ylim(0, 100); ax.legend(); fig.tight_layout(); fig.savefig(OUT + 'plot_success_vs_steps.png', dpi=150)
fig, ax = plt.subplots(figsize=(5, 3.5))
xs = np.arange(3); ax.bar(xs, [-L2[r]['point_pts'] for r in core], yerr=[[-L2[r]['point_pts'] - (-L2[r]['ci_pts'][1]) for r in core], [(-L2[r]['ci_pts'][0]) - (-L2[r]['point_pts']) for r in core]], color='#d95f02', capsize=3)
ax.set_xticks(xs); ax.set_xticklabels(core); ax.set_ylabel('Drop, Real time vs Frozen (points)'); fig.tight_layout(); fig.savefig(OUT + 'plot_paired_drop.png', dpi=150)
