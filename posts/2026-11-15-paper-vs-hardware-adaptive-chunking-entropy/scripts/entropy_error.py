"""WS-250 Part H: SmolVLA action-expert cross-attention entropy per chunk position vs L1 error to the recorded action.

  scripts/docker_py.sh -i 0.7 -m 11g -v CKPT_SNAPSHOT:/ck:ro -v DATASET_SNAPSHOT:/ds:ro -- projects/adaptive-chunking/entropy_error.py --ckpt /ck --root /ds --out OUT.npz

Aggregation (paper 2609.00908 Eq.1-2, PAPER_FACTS.md): head-mean of the softmax attention of the expert queries over the prefix keys in each
cross-attention layer (odd layer index, self_attn_every_n_layers=2), summed over those layers, renormalised to sum 1 over valid keys,
entropy E_j = -sum_i p_ji ln p_ji, final (10th) denoising step. Chunks start every n_action_steps frames (config).
Error: mean over 6 action dims of |predicted - recorded action at frame t+j| (raw dataset units); positions past the episode end excluded.
"""
import argparse, json, time
import numpy as np
import torch
import torch.nn as nn


def install_hook(policy):
    vwe = policy.model.vlm_with_expert
    rec = {"on": False, "probs": []}
    orig_cross = vwe.forward_cross_attn_layer
    orig_eager = vwe.eager_attention_forward

    def cross(*args, **kw):
        rec["in_cross"] = True
        try:
            return orig_cross(*args, **kw)
        finally:
            rec["in_cross"] = False

    def eager(attention_mask, batch_size, head_dim, query_states, key_states, value_states):
        if rec["on"] and rec.get("in_cross"):
            nh, nkv = vwe.num_attention_heads, vwe.num_key_value_heads
            k = key_states[:, :, :, None, :].expand(batch_size, key_states.shape[1], nkv, nh // nkv, head_dim)
            k = k.reshape(batch_size, key_states.shape[1], nh, head_dim).float().transpose(1, 2)
            q = query_states.float().transpose(1, 2)
            w = torch.matmul(q, k.transpose(2, 3)) * head_dim ** -0.5
            w = torch.where(attention_mask[:, None, :, :], w, torch.finfo(w.dtype).min)
            p = nn.functional.softmax(w, dim=-1)           # B,H,Q,N
            rec["probs"].append((p.mean(1)[0].cpu(), attention_mask[0].any(0).cpu()))  # head mean: Q,N ; valid keys: N
        return orig_eager(attention_mask, batch_size, head_dim, query_states, key_states, value_states)

    vwe.forward_cross_attn_layer = cross
    vwe.eager_attention_forward = eager
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default="ravediamond/so101_bowls_all_trimmed")
    ap.add_argument("--revision", default="4e5c6fda8dc5ce2252214bc086181d3df8b594b0")
    ap.add_argument("--episodes", default="172,173,174,175,176,177,178,179,180,181")
    ap.add_argument("--limit_chunks", type=int, default=None, help="smoke: first N chunks per episode")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    dev = torch.device(a.device)
    policy = SmolVLAPolicy.from_pretrained(a.ckpt).to(dev).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=a.ckpt,
                                        preprocessor_overrides={"device_processor": {"device": a.device}},
                                        postprocessor_overrides={"device_processor": {"device": "cpu"}})
    H = policy.config.chunk_size; stride = policy.config.n_action_steps
    rec = install_hook(policy)
    eps = [int(x) for x in a.episodes.split(",")]
    ds = LeRobotDataset(a.repo, root=a.root, episodes=eps, revision=a.revision, video_backend="pyav")
    ep_idx = np.array(ds.hf_dataset["episode_index"]); acts = np.stack([np.asarray(x, dtype=np.float32) for x in ds.hf_dataset["action"]])
    torch.manual_seed(a.seed)
    E, L, V, EP, T = [], [], [], [], []
    t0 = time.time()
    for e in eps:
        rows = np.where(ep_idx == e)[0]
        starts = rows[::stride]
        if a.limit_chunks:
            starts = starts[:a.limit_chunks]
        for s in starts:
            it = ds[int(s)]
            obs = {k: v for k, v in it.items() if k.startswith("observation.")}
            obs["task"] = it["task"]
            rec["probs"].clear(); rec["on"] = True
            with torch.no_grad():
                chunk = policy.predict_action_chunk(pre(obs))
                pred = post(chunk)[0].float().cpu().numpy()[:, :6]
            rec["on"] = False
            n_steps = policy.config.num_steps
            per_step = len(rec["probs"]) // n_steps
            assert per_step * n_steps == len(rec["probs"]) and per_step > 0, (len(rec["probs"]), n_steps)
            last = rec["probs"][-per_step:]
            P = sum(p for p, _ in last); valid = last[0][1]
            P = P / P.sum(-1, keepdim=True)                  # Norm: sum to one over keys
            ent = (-(P.clamp_min(1e-30) * P.clamp_min(1e-30).log()).sum(-1)).numpy()  # Q
            assert ent.shape[0] == H, ent.shape
            n_valid = min(H, rows[-1] - s + 1)
            err = np.full(H, np.nan, dtype=np.float32); ok = np.zeros(H, bool)
            err[:n_valid] = np.abs(pred[:n_valid] - acts[s:s + n_valid]).mean(-1); ok[:n_valid] = True
            E.append(ent); L.append(err); V.append(ok); EP.append(e); T.append(int(s - rows[0]))
            if len(E) <= 2:
                print("shapes: layers/step", per_step, "P", tuple(P.shape), "valid keys", int(valid.sum()), "of", valid.numel(),
                      "row-sum", float(P.sum(-1).mean()), "ent range", float(ent.min()), float(ent.max()),
                      "ln N_valid", float(np.log(valid.sum().item())), flush=True)
        print("episode", e, "chunks so far", len(E), round(time.time() - t0), "s", flush=True)
    np.savez(a.out, entropy=np.stack(E), err=np.stack(L), valid=np.stack(V), episode=np.array(EP), t=np.array(T),
             stride=stride, chunk=H, layers_per_step=per_step)
    print("saved", a.out, "chunks", len(E))


if __name__ == "__main__":
    main()
