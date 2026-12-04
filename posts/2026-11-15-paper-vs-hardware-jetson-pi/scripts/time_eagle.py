"""Time EagleVLA-Edge pi0.5 server per chunk. Usage: time_eagle.py SERVER MODEL MMPROJ FRAMES_DIR OUT_JSON [PERSISTENT 0/1]
Per chunk = wall clock of reset+image x2+state+infer (one pair, reset each time). 20 warm-ups then the 50 pairs."""
import sys, os, json, time, subprocess, resource, numpy as np
from urllib.request import urlopen
srv, model, mm, frames, out = sys.argv[1:6]; pers = len(sys.argv) > 6 and sys.argv[6] == "1"
sys.path.insert(0, os.path.expanduser("~/scratch/WS-247/edge/python"))
from jetson_pi_foreground import ForegroundSession
noise = os.path.dirname(out) + "/noise_seed0_10x32.bin"
np.random.default_rng(0).standard_normal((10, 32)).astype("float32").tofile(noise)
env = dict(os.environ, PI_MODEL="pi05", PI0_ACTION_NOISE_BIN=noise)
if pers: env.update(PI0_PERSISTENT_CUDA_GRAPH="1", PI0_DECODE_UNROLL="10")
log = open(out + ".server.log", "w")
p = subprocess.Popen([srv, "-m", model, "--mmproj", mm, "-ngl", "99", "--host", "127.0.0.1", "--port", "18200", "-np", "1", "-c", "8192", "--chat-template", "vicuna"], env=env, stdout=log, stderr=subprocess.STDOUT)
t0 = time.time()
while True:
    if p.poll() is not None: raise SystemExit("server exited, see log")
    try:
        if urlopen("http://127.0.0.1:18200/health", timeout=1).status == 200: break
    except Exception: time.sleep(1)
    if time.time() - t0 > 600: p.kill(); raise SystemExit("not ready")
print("ready in", round(time.time() - t0, 1), "s", flush=True)
s = ForegroundSession("http://127.0.0.1:18200", timeout=300)
man = json.load(open(frames + "/manifest.json"))
rows = []; peak = 0
def rss():
    return int(open(f"/proc/{p.pid}/status").read().split("VmHWM:")[1].split()[0]) // 1024
for i in range(20 + len(man)):
    m = man[i % len(man)]
    st = np.zeros(32, dtype=np.float32); st[:6] = m["state"]
    t = time.perf_counter()
    a, meta = s.predict([m["front_top_camera"], m["wrist_camera"]], m["text"], st, reset=True)
    w = (time.perf_counter() - t) * 1000
    rows.append({"i": i, "warm": i < 20, "wall_ms": w, "total_ms": meta.get("total_ms"), "encode_ms": meta.get("encode_ms"), "decode_ms": meta.get("decode_ms"), "shape": list(np.asarray(a).shape)})
    if i in (0, 19, 69): print(rows[-1], flush=True)
res = {"peak_rss_mb_server_VmHWM": rss(), "persistent": pers, "rows": rows}
json.dump(res, open(out, "w"), indent=1)
p.terminate(); p.wait(20)
r = [x["wall_ms"] for x in rows if not x["warm"]]; tm = [x["total_ms"] for x in rows if not x["warm"] and x["total_ms"]]
print("wall median %.1f p95 %.1f ms; server total median %.1f ms; peakRSS %d MB" % (np.median(r), np.percentile(r, 95), np.median(tm) if tm else -1, res["peak_rss_mb_server_VmHWM"]))
