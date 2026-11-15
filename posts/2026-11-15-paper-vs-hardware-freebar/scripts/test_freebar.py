"""Hand-computed check of FreeBarProcessor (one step): x=0, v=1 on H=3, d=1, end=2, Y=0, t=1 gives out = [-4, 1 - 5 e^-3, 1]."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_freebar as fb  # noqa: E402


def test_one_step_hand():
    p = fb.FreeBarProcessor()
    x = torch.zeros(1, 3, 1)
    Y = torch.zeros(1, 2, 1)
    out = p.denoise_step(x, Y, 1, torch.tensor(1.0), lambda xx: torch.ones_like(xx), 2)
    want = torch.tensor([1 - 5.0, 1 - 5 * math.exp(-3), 1.0]).view(1, 3, 1)
    assert torch.allclose(out, want, atol=1e-5), (out, want)


def test_weights():
    w = fb.freebar_weights(2, 5, 8, 3.0)
    assert w[:2].tolist() == [1.0, 1.0] and w[5:].sum() == 0
    assert abs(float(w[4]) - math.exp(-3)) < 1e-6


def test_no_leftover_is_passthrough():
    p = fb.FreeBarProcessor()
    x = torch.zeros(1, 3, 1)
    assert torch.equal(p.denoise_step(x, None, 1, torch.tensor(0.5), lambda xx: xx + 2, 2), x + 2)
