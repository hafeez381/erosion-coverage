"""P17 DN1-only arm (`train.py --dn-sides in`): A keeps full Dual-Null's constraint, B is left free."""
import pytest
import torch

from ec.dualnull.project import random_basis
from ec.dualnull.wrapper import drop_out_side, proj_cols, proj_rows


def test_drop_out_side_keeps_input_bases_and_empties_output_bases():
    g = torch.Generator().manual_seed(0)
    bases = {(0, "q_proj"): (random_basis(64, 16, g), random_basis(48, 8, g)),
             (0, "k_proj"): (random_basis(64, 16, g), random_basis(32, 4, g))}
    dn1 = drop_out_side(bases)
    for k, (qi, qo) in bases.items():
        assert dn1[k][0] is qi                                   # input side untouched (shared tensors stay shared)
        assert dn1[k][1].shape == (qo.shape[0], 0)
    B = torch.randn(48, 8, generator=g)
    assert torch.equal(proj_cols(B, dn1[(0, "q_proj")][1]), B)  # empty basis: identity on B
    A = torch.randn(8, 64, generator=g)
    assert (proj_rows(A, dn1[(0, "q_proj")][0]) @ bases[(0, "q_proj")][0]).norm() < 1e-5


@pytest.mark.lm
def test_dn1_wrapper_constrains_A_only():
    from test_c8 import _setup
    from ec.dualnull.wrapper import DualNullLoRA

    pm, tok, ids, ref, bases = _setup()
    dn = DualNullLoRA(pm, drop_out_side(bases), scale=1 / 8)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.zero_()
    dn.init_balanced_svd_()
    with torch.no_grad():
        out = pm(input_ids=ids).logits
    assert (out - ref).abs().max() / ref.abs().max() < 1e-4           # step 0 still exact
    dn.add_grad_hooks()
    params = [dn.A(k) for k in dn.mods] + [dn.B(k) for k in dn.mods]
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.1)
    for _ in range(2):
        pm(input_ids=ids, labels=ids).loss.backward()
        opt.step()
        opt.zero_grad()
        dn.project_()
    ra, rb = dn.residual()
    assert ra < 1e-5 and rb == 0.0                                    # rb is 0 by construction: no output basis
    k = (2, "down_proj")
    B, Qo = dn.B(k).float(), bases[k][1].float()
    assert (Qo.T @ B).norm() / B.norm() > 1e-2                        # B does enter the old protected output space
