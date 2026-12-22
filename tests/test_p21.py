import torch

from scripts.p21_scaled import scaled, update_norm


def test_scaled_adapter_hits_the_target_norm_and_leaves_the_source_alone():
    torch.manual_seed(0)
    fin = {"scale": 0.125, "init": None, "adapter": {k: (torch.randn(2, 5), torch.randn(7, 2)) for k in "ab"}}
    full = lambda f: torch.cat([(f["scale"] * B @ A).flatten() for A, B in f["adapter"].values()])
    assert abs(update_norm(fin) - float(full(fin).norm())) < 1e-4
    before = full(fin).clone()
    new, c = scaled(fin, 0.4 * update_norm(fin))
    assert abs(c - 0.4) < 1e-6 and torch.allclose(full(new), 0.4 * before, atol=1e-6) and torch.equal(full(fin), before)


def test_update_norm_counts_the_dual_null_start_as_part_of_w():
    torch.manual_seed(1)
    A0, B0, A, B = torch.randn(2, 5), torch.randn(7, 2), torch.randn(2, 5), torch.randn(7, 2)
    fin = {"scale": 0.5, "adapter": {"0.q_proj": (A, B)}, "init": {"0.q_proj": (A0, B0)}}
    assert abs(update_norm(fin) - float((0.5 * (B @ A - B0 @ A0)).norm())) < 1e-4
    assert update_norm({**fin, "adapter": fin["init"]}) < 1e-6          # untrained Dual-Null changes nothing
