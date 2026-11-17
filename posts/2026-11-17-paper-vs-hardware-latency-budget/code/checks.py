import json, sys, numpy as np, torch
sys.path.insert(0, '/r/paper-vs-hardware/latency-budget')
import lb
R = '/r/paper-vs-hardware/latency-budget/results/'
# check 6.1 schedule d=3 s=8
ks, cur = lb.schedule(24, 8, 3, 15)
out = ['d=3 s=8 usable=15', 'chunks (t_k, active): %s' % ks[:3]]
for t in (0, 2, 3, 10, 11, 18, 19): out.append('t=%d -> %s' % (t, cur[t]))
assert ks[:3] == [(0, 3), (8, 11), (16, 19)] and cur[11] == (1, 3) and cur[2] is None and cur[3] == (0, 3)
open(R + 'check_schedule.txt', 'w').write('\n'.join(out) + '\nPASS\n')
pol, st = lb.load('R100'); env = lb.make_env()
o, _ = env.reset(seed=1000); print('obs', {k: (v.shape, v.dtype) for k, v in o.items()})
g = torch.Generator(device='cuda').manual_seed(1000); a = lb.chunk(pol, st, [o, o], g); print('chunk', tuple(a.shape), 'action', a[0].tolist())
res = {}
for cond, d in (('frozen', 0), ('real', 3)):
    r1 = lb.episode(pol, st, env, 1000, d); r2 = lb.episode(pol, st, env, 1000, d); r3 = lb.episode(pol, st, env, 1001, d)
    same = r1['success'] == r2['success'] and r1['acts'].shape == r2['acts'].shape and np.abs(r1['acts'] - r2['acts']).max() < 1e-4
    res[cond] = dict(ep1000=[r1['success'], r1['steps'], round(r1['max_reward'], 4)], ep1000_again=[r2['success'], r2['steps']], ep1001=[r3['success'], r3['steps']], deterministic=bool(same))
    print(cond, res[cond])
json.dump(res, open(R + 'check_run.json', 'w'), indent=1)
