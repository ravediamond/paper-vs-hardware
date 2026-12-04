"""FailBench part C judge (WS-245). One model, whole-frame and/or crop mode, over the manifest. Runs on the vast instance.
Usage: judge.py --model HF_ID --tag NAME --manifest M.csv --videos "rollouts=ROOT,armnetbench=ROOT" --out DIR [--limit N] [--boxes-from DIR] [--modes whole,crop]
Score = log P(Success) - log P(Failure) for the first answer token; prediction at threshold 0. Frames: 16 top + 16 wrist evenly spaced stills (paper: 32 stills)."""
import argparse, json, os, re, subprocess, sys, hashlib, concurrent.futures as cf
import numpy as np, pandas as pd, torch
from PIL import Image
ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--tag"); ap.add_argument("--manifest"); ap.add_argument("--videos"); ap.add_argument("--out")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--boxes-from", default=""); ap.add_argument("--modes", default="whole,crop")
ap.add_argument("--localizer", default=""); ap.add_argument("--frames", type=int, default=16); ap.add_argument("--width", type=int, default=640)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
roots = dict(kv.split("=") for kv in a.videos.split(","))
CAM = {"rollouts": {"top": "front_top_camera", "wrist": "wrist_camera"}, "armnetbench": {"top": "top", "wrist": "wrist"}}
import imageio_ffmpeg
FF = imageio_ffmpeg.get_ffmpeg_exe(); CACHE = "/root/frames"; os.makedirs(CACHE, exist_ok=True)

def frame(row, view, t):
    cam = CAM[row.source][view]
    p = f"{roots[row.source]}/videos/observation.images.{cam}/chunk-{int(row[view+'_chunk']):03d}/file-{int(row[view+'_file']):03d}.mp4"
    k = hashlib.md5(f"{p}{t:.3f}{a.width}".encode()).hexdigest(); f = f"{CACHE}/{k}.jpg"
    if not os.path.exists(f):
        subprocess.run([FF, "-v", "error", "-ss", f"{t:.3f}", "-i", p, "-frames:v", "1", "-vf", f"scale={a.width}:-2", "-q:v", "2", f], check=True)
    return Image.open(f).convert("RGB")

def frames(row, view, n):
    t0, t1 = float(row[view + "_t0"]), float(row[view + "_t1"]); ts = [t0 + (i + 0.5) / n * (t1 - t0) for i in range(n)]
    with cf.ThreadPoolExecutor(8) as ex: return list(ex.map(lambda t: frame(row, view, t), ts))

m = pd.read_csv(a.manifest)
if a.limit: m = pd.concat([m[m.source == s].groupby("label").head(a.limit) for s in m.source.unique()])
from transformers import AutoProcessor, AutoModelForImageTextToText
def load(name):
    pr = AutoProcessor.from_pretrained(name); pr.image_processor.max_pixels = 448 * 448; pr.image_processor.min_pixels = 64 * 28 * 28
    md = AutoModelForImageTextToText.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    return pr, md
pr, md = load(a.model)
tok = pr.tokenizer
ids = {w: [tok.encode(x, add_special_tokens=False)[0] for x in (w, " " + w)] for w in ("Success", "Failure")}
print("answer token ids", ids, flush=True)

@torch.no_grad()
def chat(imgs, text, gen=0):
    msgs = [{"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": text}]}]
    prompt = pr.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    x = pr(text=[prompt], images=imgs, return_tensors="pt").to("cuda")
    if gen: return tok.decode(md.generate(**x, max_new_tokens=gen, do_sample=False)[0, x["input_ids"].shape[1]:], skip_special_tokens=True), x["input_ids"].shape[1]
    lg = md(**x, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
    s = lambda w: torch.logsumexp(lg[ids[w]], 0).item()
    return s("Success") - s("Failure"), x["input_ids"].shape[1]

JUDGE = ('The images show a completed attempt by a robot at the task: "{task}". The first {n} images are from the fixed top camera and the next {n} images '
         'are from the wrist camera, each in time order. Did the attempt succeed? Answer with exactly one word: Success or Failure.')
LOC = ('These {k} frames, in time order, show a robot attempting the task: "{task}". Return one bounding box around the region of the image where the outcome '
       'of the task can be seen, as JSON [x1, y1, x2, y2] with coordinates from 0 to 1000 relative to the image size. Output only the JSON.')
boxes = {}
if a.boxes_from and os.path.exists(a.boxes_from): boxes = json.load(open(a.boxes_from))
def localize(row, top):
    if row.ep in boxes: return boxes[row.ep]
    sel = [top[i] for i in np.linspace(0, len(top) - 1, 4).round().astype(int)]
    txt, _ = chat(sel, LOC.format(k=4, task=row.task), gen=60)
    mm = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", txt)
    v = [float(q) for q in mm.groups()] if mm else []
    ok = len(v) == 4 and v[2] > v[0] + 20 and v[3] > v[1] + 20
    boxes[row.ep] = dict(box=[min(max(q, 0), 1000) for q in v] if ok else [0, 0, 1000, 1000], parsed=bool(ok), raw=txt[:120])
    return boxes[row.ep]
def crop(img, b):
    w, h = img.size; x1, y1, x2, y2 = b; return img.crop((int(x1 / 1000 * w), int(y1 / 1000 * h), max(int(x2 / 1000 * w), int(x1 / 1000 * w) + 8), max(int(y2 / 1000 * h), int(y1 / 1000 * h) + 8)))

modes = a.modes.split(","); recs = []; n = a.frames
for i, row in enumerate(m.itertuples()):
    row = pd.Series(row._asdict()); top, wr = frames(row, "top", n), frames(row, "wrist", n)
    if i < 2: print("check", row.ep, "top", top[0].size, "wrist", wr[0].size, "frames", len(top), len(wr), flush=True)
    for mode in modes:
        t = top
        if mode == "crop":
            b = localize(row, top); t = [crop(f, b["box"]) for f in top]
        sc, nt = chat(t + wr, JUDGE.format(task=row.task, n=n))
        recs.append(dict(ep=row.ep, source=row.source, label=int(row.label), length=int(row.length), mode=mode, model=a.tag, score=sc, tokens=nt))
        if i < 2: print("check", row.ep, mode, "score", round(sc, 3), "tokens", nt, "crop size", t[0].size, flush=True)
    if i % 20 == 0:
        print(i, len(m), flush=True); pd.DataFrame(recs).to_csv(f"{a.out}/{a.tag}_scores.csv", index=False); json.dump(boxes, open(f"{a.out}/{a.tag}_boxes.json", "w"))
pd.DataFrame(recs).to_csv(f"{a.out}/{a.tag}_scores.csv", index=False); json.dump(boxes, open(f"{a.out}/{a.tag}_boxes.json", "w"))
json.dump(dict(n=len(m), tag=a.tag, box_unparsed=sum(not v["parsed"] for v in boxes.values())), open(f"{a.out}/done.json", "w"))
