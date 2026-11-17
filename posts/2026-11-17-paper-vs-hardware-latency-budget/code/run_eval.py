"""resumable eval: python run_eval.py ROW COND  (COND frozen|real). Appends to results/rows.jsonl. d from results/latency_<row>.json."""
import json, math, os, sys, glob
sys.path.insert(0, '/r/paper-vs-hardware/latency-budget')
import lb
R = '/r/paper-vs-hardware/latency-budget/results/'
row, cond = sys.argv[1], sys.argv[2]
d = 0
if cond != 'frozen':
    lat = json.load(open(R + f'latency_{row}.json'))
    d = max(1, math.ceil(lat['p50_ms'] / (1000 * lat['dt_s'])))
pol, st = lb.load(row); env = lb.make_env()
if not os.path.exists(R + 'env.json'):
    import importlib.metadata as md
    json.dump(dict(ckpt_path=lb.CKPT, ckpt_revision=lb.CKPT.rstrip('/').split('/')[-1], lerobot=md.version('lerobot'), gym_pusht=md.version('gym-pusht'),
                   pymunk=md.version('pymunk'), n_action_steps=pol.config.n_action_steps, horizon=pol.config.horizon, n_obs_steps=pol.config.n_obs_steps,
                   usable_chunk=pol.config.horizon - pol.config.n_obs_steps + 1, fps=env.metadata['render_fps'], max_steps=300, seeds=[1000, 1049],
                   rows=['R10', 'R25', 'R100'], optional_rows='R-c1, R-c8 skipped: no WS-254 checkpoint on disk (ls ~/scratch/WS-254/vast_run/results = ctl out)',
                   exploratory='R100D (100 steps DDIM)'), open(R + 'env.json', 'w'), indent=1)
done = set()
if os.path.exists(R + 'rows.jsonl'):
    for l in open(R + 'rows.jsonl'):
        j = json.loads(l); done.add((j['row'], j['cond'], j['seed']))
for sd in lb.SEEDS:
    if (row, cond, sd) in done: continue
    r = lb.episode(pol, st, env, sd, d, s=pol.config.n_action_steps)
    rec = dict(row=row, cond=cond, seed=sd, d=d, success=bool(r['success']), steps=r['steps'], max_reward=r['max_reward'], tts_s=(r['steps'] / env.metadata['render_fps']) if r['success'] else None)
    open(R + 'rows.jsonl', 'a').write(json.dumps(rec) + '\n'); print(rec, flush=True)
