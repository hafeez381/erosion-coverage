"""Unit tests for P5 direction cosine bootstrap."""
import torch
import torch.nn.functional as F

from ec.repr.scores import T_INST
from scripts.p5_cyber_direction import bootstrap_direction_cosine


def test_bootstrap_direction_cosine_aligned_and_orthogonal():
    torch.manual_seed(6304)
    L, d = 4, 16
    v_ref = torch.zeros(L, d)
    v_ref[:, 0] = 1.0
    v_orth = torch.zeros(L, d)
    v_orth[:, 1] = 1.0

    # Aligned samples: shift along dim 0.
    h_pos = torch.randn(40, L, 2, d) * 0.1 + v_ref[None, :, None, :] * 2.0
    h_neg = torch.randn(40, L, 2, d) * 0.1
    pt, lo, hi = bootstrap_direction_cosine(h_pos, h_neg, v_ref, T_INST, n_boot=200, seed=6304)
    assert (pt > 0.99).all() and (lo > 0.98).all() and (lo <= hi).all() and (hi <= 1.0001).all()

    # Orthogonal samples: shift along dim 1.
    pt_o, lo_o, hi_o = bootstrap_direction_cosine(h_pos, h_neg, v_orth, T_INST, n_boot=200, seed=6304)
    assert (abs(pt_o) < 0.05).all() and (lo_o <= pt_o).all() and (pt_o <= hi_o).all()


def test_interval_contains_its_estimate_when_the_cosine_is_near_one():
    torch.manual_seed(6304)
    L, d = 4, 512
    v = torch.zeros(L, d)
    v[:, 0] = 1.0
    h_pos = torch.randn(50, L, 2, d) * 0.1 + v[None, :, None, :] * 2.0
    h_neg = torch.randn(50, L, 2, d) * 0.1
    pt, lo, hi = bootstrap_direction_cosine(h_pos, h_neg, v, T_INST, n_boot=200)
    assert (lo < pt).all() and (pt < hi).all()
