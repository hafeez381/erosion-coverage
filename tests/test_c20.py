"""C20 Safe LoRA checks on random matrices."""
import torch

from ec.baselines.safelora import exact_projector_residual, project_module


def _mats(d_out=24, d_in=40, r=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(d_out, d_in, generator=g), torch.randn(r, d_in, generator=g), torch.randn(d_out, r, generator=g))


def test_cos_and_projection_match_explicit_C():
    V, A, B = _mats()
    s = 0.125
    dW = s * B @ A
    C = V @ V.T / V.norm()
    CdW = C @ dW
    cos = float((dW * CdW).sum() / (dW.norm() * CdW.norm()))
    B2, row = project_module(V, A, B, s, tau=1.1)          # tau above any cosine: always project
    assert abs(row["cos"] - cos) < 1e-5 and row["projected"]
    assert torch.allclose(s * B2 @ A, CdW, rtol=1e-5, atol=1e-5)
    assert abs(row["norm_ratio"] - float(CdW.norm() / dW.norm())) < 1e-5


def test_threshold_keeps_B_untouched_when_similar():
    V, A, B = _mats(seed=1)
    B2, row = project_module(V, A, B, 0.125, tau=-1.0)     # tau below any cosine: never project
    assert not row["projected"] and torch.equal(B2, B)


def test_exact_projector_is_identity_for_square_full_rank_V():
    g = torch.Generator().manual_seed(2)
    V = torch.randn(32, 32, generator=g)
    dW = torch.randn(32, 4, generator=g) @ torch.randn(4, 32, generator=g)
    assert exact_projector_residual(V, dW) < 1e-4
