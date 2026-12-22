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
