import torch

from scripts.p35_rotation import fit_map, recon


def _data(n, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g)
    R = torch.linalg.qr(torch.randn(d, d, generator=g))[0]
    return X, 2.0 * (X - 1.0) @ R.T + 3.0


def test_map_recovers_a_similarity_transform():
    X, Y = _data(200, 16)
    f = fit_map(X[:150], Y[:150], 0.0)
    assert torch.allclose(f(X[150:]), Y[150:], atol=1e-3)
    assert recon(X, Y, 0.0, torch.arange(200).numpy() % 5) > 0.999


def test_regularized_map_leaves_unseen_directions_alone():
    """The fit prompts span 4 of 16 dimensions: outside them the map must act like the identity up to scale."""
    g = torch.Generator().manual_seed(1)
    X = torch.zeros(50, 16)
    X[:, :4] = torch.randn(50, 4, generator=g)
    f = fit_map(X, X, 1e-3)
    h = torch.randn(5, 16, generator=g)
    assert torch.allclose(f(h), h, atol=1e-4)
