from types import SimpleNamespace

import torch

import ec.dualnull.leak as leak


class Toy(torch.nn.Module):
    """One adapted projection: ids -> embedding x -> W x -> logits."""
    def __init__(self):
        super().__init__()
        self.emb, self.W, self.head = torch.nn.Embedding(11, 6), torch.nn.Linear(6, 5, bias=False), torch.nn.Linear(5, 11)

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.head(self.W(self.emb(input_ids))))


def test_demo_leaks_match_the_definition_and_vanish_in_the_null_space(monkeypatch):
    torch.manual_seed(0)
    m, demos = Toy(), [torch.randint(0, 11, (1, 3)), torch.randint(0, 11, (1, 2))]
    monkeypatch.setattr(leak, "module", lambda model, l, name: model.W)
    X, G = [], []
    for ids in demos:
        x = m.emb(ids)[0].detach()
        y = m.W(x).detach().requires_grad_()
        lg = m.head(y)[:-1]
        torch.nn.functional.cross_entropy(lg, ids[0, 1:], reduction="sum").backward()
        X.append(x), G.append(y.grad)
    X, G = torch.cat(X), torch.cat(G)
    A, B = torch.randn(2, 6), torch.randn(5, 2)
    want = float((A @ X.T).norm() / (A.norm() * X.norm())), float((B.T @ G.T).norm() / (B.norm() * G.norm()))
    got = leak.demo_leaks(m, demos, {"0.q_proj": (A, B)}, scale=2.0)["0.q_proj"]
    assert max(abs(x - y) for x, y in zip(got, want)) < 1e-5
    null = lambda M: torch.linalg.svd(M, full_matrices=True).Vh[torch.linalg.matrix_rank(M):]
    A0, B0 = null(X), null(G).T
    assert len(A0) and B0.shape[1] and max(leak.demo_leaks(m, demos, {"0.q_proj": (A0, B0)})["0.q_proj"]) < 1e-5
