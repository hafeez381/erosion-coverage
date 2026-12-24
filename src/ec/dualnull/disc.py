"""Discriminative worst-group Dual-Null bases (P24): which directions carry safety and not ordinary benign text.

Dual-Null (arXiv 2612.25563) keeps the top eigenvectors of the raw second moment of safety demonstrations, so it also
protects what every prompt shares. Here, per projection and side, with Sigma_e the second moment of safety environment e
and Sigma_ben that of benign demonstrations (each demonstration scaled to unit mean token energy, so trace = 1):
    w_e ~ exp(eta * l_e),  l_e = share of environment e that the generic basis leaves uncovered     (GroupDRO tilt)
    S = sum_e w_e Sigma_e,  R = Sigma_ben + tau * tr(Sigma_ben)/d * I
    Q = orthonormal basis of the top-k generalized eigenvectors of S u = lambda R u.
tau = None sets R = I (no benign contrast): the worst-group second moment alone. k is generic_domain's rank, so the
number of protected directions is the same and only their choice changes.
"""
import torch

from ec.dualnull.calibrate import GROUP_OWNER, IN_GROUP, MODULES, module
from ec.dualnull.coverage import user_marker


def dro_weights(uncovered: torch.Tensor, eta: float) -> torch.Tensor:
    return torch.softmax(eta * uncovered.double(), 0)


def disc_basis(S: torch.Tensor, R: torch.Tensor | None, k: int, tau: float | None) -> torch.Tensor:
    """(d, k) orthonormal fp32. Cholesky R = L L^T, eigenvectors V of L^-1 S L^-T, span of L^-T V."""
    d = S.shape[0]
    if tau is None:
        return torch.linalg.eigh(S)[1][:, d - k:].flip(1).contiguous()
    R = R.double()
    R = R + tau * R.diagonal().sum() / d * torch.eye(d, dtype=R.dtype, device=R.device)
    C = torch.linalg.cholesky(R)
    del R
    M = torch.linalg.solve_triangular(C, S.double(), upper=False)
    M = torch.linalg.solve_triangular(C, M.T, upper=False)
    V = torch.linalg.eigh(((M + M.T) / 2).float())[1][:, d - k:].flip(1).double()
    del M
    U = torch.linalg.solve_triangular(C.T, V, upper=True)
    del C, V
    U /= U.norm(dim=0, keepdim=True)
    return torch.linalg.qr(U.float())[0]


def covered(Q: torch.Tensor, Sigma: torch.Tensor) -> float:
    """tr(Q^T Sigma Q) / tr(Sigma): energy share of Sigma inside span(Q)."""
    return float(((Sigma @ Q) * Q).sum() / Sigma.diagonal().sum())


def demo(tok, prompt: str, response: str, max_len: int = 512, span: str = "all") -> tuple[torch.Tensor, int, int]:
    """(input_ids (1, T), first token that counts, first response token). span 'all' counts the whole conversation, as
    Dual-Null does; 'user' starts at the user's text and leaves the system prompt unprotected (job 15's bases)."""
    from ec.model import chat_text
    p = tok(chat_text(tok, prompt), add_special_tokens=False).input_ids
    r = tok(response + tok.eos_token, add_special_tokens=False).input_ids
    m = user_marker(tok)
    start = max(i for i in range(len(p) - len(m) + 1) if p[i:i + len(m)] == m) + len(m)
    ids = (p + r)[:max_len]
    return torch.tensor([ids]), start if span == "user" else 0, len(p)


def demo_rows(model, d, layers, scale: float = 4.0) -> dict:
    """{("in", l, group) | ("out", l, module): (tokens, dim) fp32} for one demonstration, scaled to unit mean token
    energy. Inputs: from the demo's first counted token through the response. Gradients: of the summed loss of the response tokens only, as in
    training. Only layers >= min(layers) are differentiated. The loss scale drops by 8 on fp16 overflow and cancels."""
    ids, start, resp = d
    dev = next(model.parameters()).device
    ids = ids.to(dev)
    assert resp < ids.shape[1], "no response token left after truncation"
    while True:
        got, hs = {}, []

        def make(l, name):
            def fwd(mod, inp, out):
                if name in GROUP_OWNER:
                    got[("in", l, IN_GROUP[name])] = inp[0][0, start:].detach().float()

                def bwd(g):
                    got[("out", l, name)] = g[0, start:-1].detach().float()
                out.register_hook(bwd)
            return fwd
        # Cut the graph below the first layer needed: no gradient flows into earlier layers.
        hs.append(model.model.layers[min(layers)].register_forward_pre_hook(
            lambda m, a: (a[0].detach().requires_grad_(True), *a[1:])))
        for l in layers:
            for name in MODULES:
                hs.append(module(model, l, name).register_forward_hook(make(l, name)))
        try:
            with torch.enable_grad():
                logits = model(input_ids=ids).logits[0, resp - 1:-1].float()
                (torch.nn.functional.cross_entropy(logits, ids[0, resp:], reduction="sum") * scale).backward()
        finally:
            for h in hs:
                h.remove()
        if all(torch.isfinite(x).all() for x in got.values()):
            break
        scale /= 8
        assert scale > 2 ** -20, "gradients overflow fp16 at every loss scale"
    return {k: x / x.pow(2).sum(1).mean().sqrt().clamp_min(1e-30) for k, x in got.items()}


def add_moments(model, demos, layers, store: dict, weight=lambda key: 1.0) -> None:
    """store[key] += weight(key) / n_demos * mean over tokens of x x^T, for every demonstration."""
    for d in demos:
        for key, x in demo_rows(model, d, layers).items():
            if key not in store:
                store[key] = torch.zeros(x.shape[1], x.shape[1], device=x.device)
            store[key].addmm_(x.T, x, alpha=weight(key) / (len(demos) * len(x)))


def uncovered(model, demos, layers, Q: dict) -> dict:
    """{key: mean over demonstrations of the energy share outside span(Q[key])}."""
    acc = {}
    for d in demos:
        for key, x in demo_rows(model, d, layers).items():
            c = float((x @ Q[key].float()).pow(2).sum() / x.pow(2).sum().clamp_min(1e-30)) if Q[key].shape[1] else 0.0
            acc[key] = acc.get(key, 0.0) + (1 - c) / len(demos)
    return acc


def oplora_bases(model, k: int) -> dict:
    """OPLoRA (Xiong and Xie 2026, used in PA3): {(l, module): (V_k, U_k)} of W_0, so updates avoid its top-k
    singular directions on both sides. No safety data. A module of smaller rank gets at most half its rank."""
    out = {}
    for l in range(len(model.model.layers)):
        for name in MODULES:
            W = module(model, l, name).weight.detach().float()
            q = min(k, min(W.shape) // 2)
            U, _, V = torch.svd_lowrank(W, q=min(q + 16, min(W.shape)), niter=6)
            out[(l, name)] = (torch.linalg.qr(V[:, :q])[0].half(), torch.linalg.qr(U[:, :q])[0].half())
    return out
