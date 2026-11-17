"""WS-281 latency-budget harness (PROTOCOL.md). Runs inside lerobot-jetson:0.7.0-jp6.2 with pymunk from /site."""
import glob, json, math, time
import numpy as np, torch, gymnasium as gym
import gym_pusht  # noqa: F401
from diffusers import DDIMScheduler
from safetensors import safe_open
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

CKPT = glob.glob('/hf/hub/models--lerobot--diffusion_pusht/snapshots/*/')[0]
SEEDS = list(range(1000, 1050))
ROWS = {'R10': ('ddim', 10), 'R25': ('ddim', 25), 'R100': ('ddpm', 100), 'R100D': ('ddim', 100)}
DEV = 'cuda'


def load(row):
    pol = DiffusionPolicy.from_pretrained(CKPT).to(DEV).eval()
    kind, n = ROWS[row]
    m = pol.diffusion
    if kind == 'ddim':
        m.noise_scheduler = DDIMScheduler(num_train_timesteps=100, beta_schedule='squaredcos_cap_v2',
                                          clip_sample=True, clip_sample_range=1.0, prediction_type='epsilon')
    m.num_inference_steps = n
    f = safe_open(CKPT + 'model.safetensors', 'pt')
    g = lambda k: f.get_tensor(k).float().to(DEV)
    st = dict(smin=g('normalize_inputs.buffer_observation_state.min'), smax=g('normalize_inputs.buffer_observation_state.max'),
              amin=g('unnormalize_outputs.buffer_action.min'), amax=g('unnormalize_outputs.buffer_action.max'),
              imean=g('normalize_inputs.buffer_observation_image.mean'), istd=g('normalize_inputs.buffer_observation_image.std'))
    return pol, st


def make_env():
    return gym.make('gym_pusht/PushT-v0', obs_type='pixels_agent_pos', render_mode='rgb_array')


def prep(obs, st):
    """one raw env obs -> normalised (state (1,2), image (1,3,96,96)) on GPU"""
    img = torch.from_numpy(obs['pixels']).to(DEV).permute(2, 0, 1).float().div(255)[None]
    s = torch.from_numpy(obs['agent_pos']).float().to(DEV)[None]
    img = (img - st['imean']) / st['istd']
    s = 2 * (s - st['smin']) / (st['smax'] - st['smin']) - 1
    return s, img


@torch.no_grad()
def chunk(pol, st, hist, gen):
    """full predict-chunk path: hist = last 2 raw obs. returns (usable, 2) actions in env units, usable = horizon - n_obs + 1"""
    s = torch.stack([prep(o, st)[0][0] for o in hist])[None]
    im = torch.stack([prep(o, st)[1][0] for o in hist])[None][:, :, None]  # (1,2,1cam,3,H,W)
    m = pol.diffusion
    gc = m._prepare_global_conditioning({'observation.state': s, 'observation.images': im})
    a = m.conditional_sample(1, global_cond=gc, generator=gen)
    a = a[0, m.config.n_obs_steps - 1:]
    a = (a + 1) / 2 * (st['amax'] - st['amin']) + st['amin']
    return a


def schedule(T, s, d, usable):
    """(t_k, active_k) pairs for the loop of PROTOCOL.md section 3, and per-step (chunk, index) map. d = 0 is Frozen."""
    ks, t = [], 0
    while t < T:
        ks.append((t, t + d)); t += max(s, d) if d else s
    cur = {}
    for t in range(T):
        act = [i for i, (tk, ak) in enumerate(ks) if ak <= t]
        cur[t] = None if not act else (act[-1], min(t - ks[act[-1]][0], usable - 1))
    return ks, cur


def episode(pol, st, env, seed, d, s=8, T=300):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    start = obs['agent_pos'].copy()
    usable = pol.config.horizon - pol.config.n_obs_steps + 1
    hist = [obs, obs]; chunks = {}; acts = []; maxr = 0.0
    ks, cur = schedule(T, s, d, usable)
    kmap = {tk: i for i, (tk, _) in enumerate(ks)}
    for t in range(T):
        hist = [hist[-1], obs] if t else [obs, obs]
        if t in kmap:
            chunks[kmap[t]] = chunk(pol, st, hist, gen).cpu().numpy()
        c = cur[t]
        a = start if c is None else chunks[c[0]][c[1]]
        acts.append(np.asarray(a, dtype=np.float64))
        obs, r, term, trunc, info = env.step(acts[-1])
        maxr = max(maxr, float(r))
        if info.get('is_success', False):
            return dict(success=True, steps=t + 1, max_reward=maxr, acts=np.array(acts))
        if term or trunc:
            break
    return dict(success=False, steps=len(acts), max_reward=maxr, acts=np.array(acts))
