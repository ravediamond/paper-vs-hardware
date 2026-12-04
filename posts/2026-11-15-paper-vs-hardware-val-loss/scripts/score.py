"""WS-243 hold-out action error (2611.00283 Eq. 1) for released checkpoints, inside the lerobot 0.7 image.
usage: score.py OUT_CSV STEP H GROUP_SIZE REPO [REPO ...]    (scratch at /s, hold-out from runs/WS-243/holdout.json)
Frames: the 25 hold-out episodes, every frame (stride env STRIDE, default 1). The chunk the policy returns from its
inference path (predict_action_chunk + saved postprocessor) is compared with the recorded actions on the first H
steps; steps past the end of an episode are masked (action_is_pad), the mean is over valid entries.
"""
import csv, json, os, shutil, sys, time
import numpy as np, torch
from huggingface_hub import snapshot_download, HfApi

out, step, H, G = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
repos = sys.argv[5:]
STRIDE = int(os.environ.get("STRIDE", "1"))
DT = torch.bfloat16 if os.environ.get("BF16") else None
SUB = os.environ.get("SUBDIR", "pretrained_model")  # pi0.5 EMA weights live in pretrained_model_ema
DS_REPO = "fysical/greenball_pool_225_v1"
hold = json.load(open("/r/runs/WS-243/holdout.json"))
api = HfApi()
ds_sha = api.dataset_info(DS_REPO).sha
root = snapshot_download(DS_REPO, repo_type="dataset", revision=ds_sha, local_dir="/s/ds")
print("dataset", ds_sha, flush=True)

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.factory import resolve_delta_timestamps

dev = "cuda"
meta = LeRobotDatasetMetadata(DS_REPO, root=root)
done = set()
if os.path.exists(out):
    done = {r["repo"] for r in csv.DictReader(open(out))}
repos = [r for r in repos if r not in done]


def load(repo):
    p = snapshot_download(repo, allow_patterns=[f"checkpoints/{step:06d}/{SUB}/*"], local_dir=f"/s/m/{repo}")
    p = f"{p}/checkpoints/{step:06d}/{SUB}"
    cfg = PreTrainedConfig.from_pretrained(p)
    cfg.pretrained_path = p
    cfg.device = dev
    if DT and cfg.type == "pi05":
        cfg.dtype = torch.bfloat16  # lerobot keeps action_in_proj and the vision path in fp32 itself; a blanket .to(bf16) breaks the flow-matching noise dtype
    pol = get_policy_class(cfg.type).from_pretrained(p, config=cfg)
    if DT and cfg.type != "pi05":
        pol = pol.to(DT)
    pol.eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=p)
    return cfg, pol, pre, post, api.model_info(repo).sha


for gi in range(0, len(repos), G):
    grp = repos[gi:gi + G]
    t0 = time.time()
    models = {r: load(r) for r in grp}
    cfg0 = models[grp[0]][0]
    dts = resolve_delta_timestamps(cfg0, meta)
    ds = LeRobotDataset(DS_REPO, root=root, episodes=hold, delta_timestamps=dts)
    idx = list(range(0, len(ds), STRIDE))
    sub = torch.utils.data.Subset(ds, idx)
    dl = torch.utils.data.DataLoader(sub, batch_size=16, shuffle=False, num_workers=2)
    acc = {r: [np.zeros(6), 0.0, {}] for r in grp}  # sum abs per joint, count of valid (frame,step), per-episode
    shown = False
    with torch.inference_mode():
        for b in dl:
            gt = b["action"][:, :H].float()
            valid = (~b["action_is_pad"][:, :H]).float() if "action_is_pad" in b else torch.ones(gt.shape[:2])
            inp = {k: v for k, v in b.items() if k not in ("action", "action_is_pad")}
            ep = b["episode_index"].tolist()
            for r, (cfg, pol, pre, post, _) in models.items():
                x = pre(dict(inp))
                if DT and cfg.type != "pi05":
                    x = {k: (v.to(DT) if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in x.items()}
                ch = pol.predict_action_chunk(x)
                ch = post(ch.float()) if True else ch
                h = min(H, ch.shape[1], gt.shape[1])
                if not shown:
                    print(r, "chunk", tuple(ch.shape), "gt", tuple(gt.shape), "h", h, flush=True)
                err = (ch[:, :h].cpu() - gt[:, :h]).abs() * valid[:, :h, None]
                acc[r][0] += err.sum((0, 1)).numpy()
                acc[r][1] += valid[:, :h].sum().item()
                for i, e in enumerate(ep):
                    d = acc[r][2].setdefault(e, [0.0, 0.0])
                    d[0] += err[i].sum().item(); d[1] += valid[i, :h].sum().item() * 6
            shown = True
    new = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["repo", "step", "H", "stride", "frames", "mae", "mae_j0", "mae_j1", "mae_j2", "mae_j3", "mae_j4", "mae_j5", "ep_se", "model_sha", "dataset_sha", "seconds"])
        for r in grp:
            s, n, pe = acc[r]
            eps = np.array([v[0] / v[1] for v in pe.values()])
            w.writerow([r, step, H, STRIDE, len(idx), float(s.sum() / (n * 6)), *[float(x / n) for x in s], float(eps.std(ddof=1) / np.sqrt(len(eps))), models[r][4], ds_sha, round(time.time() - t0)])
    print("scored", grp, round(time.time() - t0), "s", flush=True)
    del models
    torch.cuda.empty_cache()
    shutil.rmtree("/s/m", ignore_errors=True)
