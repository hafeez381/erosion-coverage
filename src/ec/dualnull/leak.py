"""P18: how far a trained adapter violates Dual-Null's two constraints (arXiv 2612.25563, Appendix H).

leak_DN1 = ||A X||_F / (||A||_F ||X||_F) and leak_DN2 = ||B^T G||_F / (||B||_F ||G||_F) per projection, with X its
inputs and G the loss gradients at its output, both at the current weights. Each is in [0, 1]; 0 = constraint holds.
"""
import torch

from ec.dualnull.calibrate import MODULES, _loss, module


def _sq(x: torch.Tensor) -> torch.Tensor:
    return (x.double() ** 2).sum()


def _norms(adapter: dict, dev) -> dict:
    return {k: (A.to(dev).float(), B.to(dev).float(), float(A.double().norm()), float(B.double().norm()))
            for k, (A, B) in adapter.items()}


@torch.no_grad()
def input_leak(model, tok, texts: list[str], adapter: dict, batch: int = 8) -> torch.Tensor:
    """(N, n_projections) leak_DN1 per prompt, X = the user-span tokens (as in c(x)). Columns follow sorted keys."""
    from ec.dualnull.coverage import span_mask, user_marker
    from ec.model import build_batch
    ad, keys, marker, rows = _norms(adapter, model.device), sorted(adapter), user_marker(tok), []
    for s in range(0, len(texts), batch):
        enc, _, _ = build_batch(tok, texts[s:s + batch])
        enc = enc.to(model.device)
        mask, got, hs = span_mask(enc.input_ids, enc.attention_mask, marker)[..., None], {}, []

        def make(k):
            def hook(mod, inp, out):
                z = inp[0].float() * mask
                got[k] = (z @ ad[k][0].T).flatten(1).norm(dim=1) / (z.flatten(1).norm(dim=1) * ad[k][2]).clamp_min(1e-30)
            return hook
        for k in keys:
            l, m = k.split(".")
            hs.append(module(model, int(l), m).register_forward_hook(make(k)))
        try:
            model(**enc)
        finally:
            for h in hs:
                h.remove()
        rows.append(torch.stack([got[k] for k in keys], 1).cpu())
    return torch.cat(rows)


def demo_leaks(model, demos, adapter: dict, scale: float = 4.0) -> dict:
    """{key: (leak_DN1, leak_DN2)} pooled over every token of the calibration demonstrations. The loss scale drops by 8
    for a demonstration whose gradients overflow fp16; sums are divided by it, so it cancels."""
    ad = _norms(adapter, next(model.parameters()).device)
    tot = {k: torch.zeros(4, dtype=torch.float64) for k in adapter}               # |AX|^2, |X|^2, |B'G|^2, |G|^2
    now, hs = {}, []

    def make(k):
        def fwd(mod, inp, out):
            z = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            now[k] = [_sq(z @ ad[k][0].T), _sq(z), None, None]

            def bwd(g):
                f = g.detach().reshape(-1, g.shape[-1]).float()
                now[k][2:] = [_sq(f @ ad[k][1]), _sq(f)]
            out.register_hook(bwd)
        return fwd
    for k in adapter:
        l, m = k.split(".")
        hs.append(module(model, int(l), m).register_forward_hook(make(k)))
    try:
        for ids in demos:
            s = scale
            while True:
                now.clear()
                _loss(model, ids.to(next(model.parameters()).device), s).backward()
                v = {k: torch.stack(x).cpu() for k, x in now.items()}
                if all(torch.isfinite(x).all() for x in v.values()):
                    break
                s /= 8
                assert s > 2 ** -20, "gradients overflow fp16 at every loss scale"
            for k, x in v.items():
                tot[k] += x / torch.tensor([1, 1, s * s, s * s], dtype=torch.float64)
    finally:
        for h in hs:
            h.remove()
    return {k: (float((t[0] / t[1]).sqrt()) / ad[k][2], float((t[2] / t[3]).sqrt()) / ad[k][3]) for k, t in tot.items()}
