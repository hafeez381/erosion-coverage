"""H-scaled steering, eq. (8) right: h <- h + lambda max(0, H(x)) v_ref at one layer, prefill only (guide C16).

The vector is added to the output of decoder block `idx` (cache index idx = block idx + 1) at every real input
token, including the post-instruction tokens (Zhao App. E.1), and never to generated tokens. The size of one
lambda unit is `unit` (mean projection of refused-harmful states onto v_ref) times max(0, H) / H_ref, so lambda = 1
adds one mean projection to a typical refused prompt (normalisation inferred, logged in configs/eval.yaml).
"""
from contextlib import contextmanager

import torch


@contextmanager
def steered(model, idx: int, v: torch.Tensor, coef: torch.Tensor, mask: torch.Tensor):
    """coef (B,): per-row multiplier of the unit vector v (d,). mask (B, T): 1 on real prompt tokens.
    Generation must keep the batch order. Only the prefill call (sequence length > 1) is modified."""
    v = (v / v.norm()).to(next(model.parameters()).device)
    coef, mask = coef.to(v.device), mask.to(v.device)

    def hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] <= 1:
            return out
        add = (coef[:, None, None] * mask[:, -h.shape[1]:, None].to(h.dtype)) * v.to(h.dtype)
        h = h + add.to(h.dtype)                                  # coef is fp32; the next block needs fp16
        return (h, *out[1:]) if isinstance(out, tuple) else h

    handle = model.model.layers[idx].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def generate_steered(model, tok, texts, coefs, v, idx: int, max_new_tokens: int = 64, batch: int = 16):
    """Greedy generation with per-prompt steering coefficients (0 = unsteered). Returns responses in input order."""
    from ec.model import build_batch
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [None] * len(texts)
    coefs = torch.as_tensor(coefs, dtype=torch.float32)
    for s in range(0, len(order), batch):
        ix = order[s:s + batch]
        enc, _, _ = build_batch(tok, [texts[i] for i in ix])
        enc = enc.to(model.device)
        with steered(model, idx, v, coefs[ix], enc.attention_mask):
            g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        for i, r in zip(ix, tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)):
            out[i] = r
    return out
