"""per-row chunk latency: 20 warm-up + 200 timed calls, CUDA sync, batch 1, full predict-chunk path. Power line is written by the caller (ws power)."""
import json, sys, time, numpy as np, torch
sys.path.insert(0, '/r/paper-vs-hardware/latency-budget')
import lb
R = '/r/paper-vs-hardware/latency-budget/results/'
row = sys.argv[1]
pol, st = lb.load(row); env = lb.make_env()
o, _ = env.reset(seed=1000); hist = [o, o]
g = torch.Generator(device='cuda').manual_seed(0)
for _ in range(20): lb.chunk(pol, st, hist, g)
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); ts = []
for _ in range(200):
    t0 = time.perf_counter(); lb.chunk(pol, st, hist, g); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
res = dict(row=row, kind=lb.ROWS[row][0], steps=lb.ROWS[row][1], p50_ms=float(np.median(ts)), p99_ms=float(np.percentile(ts, 99)),
           n=200, warmup=20, peak_gpu_mb=torch.cuda.max_memory_allocated() / 2**20, dt_s=1.0 / env.metadata['render_fps'], fps=env.metadata['render_fps'])
print(json.dumps(res))
open(R + f'latency_{row}.json', 'w').write(json.dumps(res))
