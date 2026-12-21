"""Unit tests for P8 length-direction estimation and orthogonalization."""
import numpy as np
import torch
import torch.nn.functional as F

from scripts.p8_length_robust import length_direction, orthogonalize
from scripts.p8_length_robust_h import IM_START, last_k_bounds


def test_last_k_bounds_clamps_to_user_turn():
    # [pad, pad, <|im_start|>, sys, \n, s1, s2, <|im_start|>, user, \n, u1, u2] -> t_inst = 11, user starts at 10.
    ids = torch.tensor([0, 0, IM_START, 10, 11, 12, 13, IM_START, 872, 198, 50, 51])
    mask = torch.tensor([0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    assert last_k_bounds(ids, mask, t_inst=11, k=1) == (11, 12)
    assert last_k_bounds(ids, mask, t_inst=11, k=2) == (10, 12)
    # k=6 must stop at user_start=10 and not cross into system prompt or padding.
    assert last_k_bounds(ids, mask, t_inst=11, k=6) == (10, 12)


def test_length_direction_and_orthogonalize_removes_length_component():
    rng = np.random.default_rng(6304)
    N, L, d = 200, 4, 16
    lengths = rng.uniform(10, 100, size=N)
    e0 = torch.zeros(L, d)
    e0[:, 0] = 1.0
    e1 = torch.zeros(L, d)
    e1[:, 1] = 1.0

    # Construct activations whose length variation lies purely along e0.
    torch.manual_seed(6304)
    h = torch.randn(N, L, d) * 0.1 + torch.tensor(lengths, dtype=torch.float32)[:, None, None] * e0[None] * 0.2
    u = length_direction(h, lengths)
    assert (F.cosine_similarity(u, e0, dim=-1) > 0.99).all()

    # v = (e0 + e1) / sqrt(2); orthogonalizing out u leaves e1.
    v = F.normalize(e0 + e1, dim=-1)
    v_orth = orthogonalize(v, u)
    assert (torch.abs((v_orth * u).sum(-1)) < 1e-5).all()
    assert (F.cosine_similarity(v_orth, e1, dim=-1) > 0.99).all()
