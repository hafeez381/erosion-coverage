"""Coverage c(x) of a prompt under Dual-Null bases (guide C9, eq. 6).

Input side: for each of the 4 distinct adapted inputs per layer (q/k/v share one, gate/up share one; 144 in all)
and each token from the first user-content token to t_post, c(z) = ||Q_in^T z||^2 / ||z||^2. Mean over tokens,
then over the inputs, gives c(x). System-prompt tokens are excluded (Ablation 6 tests that choice).
Output side: c_out(g) with Q_out on the gradient of theta_0's own refusal, over the same span plus the response,
skipping tokens whose gradient is exactly zero (e.g. prompt tokens at the last layer, where no loss flows).
"""
from pathlib import Path

import torch

from ec.dualnull.bases import load_Q
from ec.dualnull.calibrate import MODULES, module

GROUPS = ["qkv", "o", "gate_up", "down"]
OWNER = {"qkv": "q_proj", "o": "o_proj", "gate_up": "gate_proj", "down": "down_proj"}


def ratio(z: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """Per row of z (n, d): ||Q^T z||^2 / ||z||^2 in fp32. Q (d, k) orthonormal (k = 0 gives 0)."""
    z = z.float()
    if Q.shape[1] == 0:
        return torch.zeros(z.shape[0], device=z.device)
    return (z @ Q.float()).pow(2).sum(-1) / z.pow(2).sum(-1).clamp_min(1e-30)


def load_in_bases(path, n_layers: int, device) -> dict:
    """{(layer, group): Q_in fp16} for the 4 input groups of every layer."""
    out = {}
    for l in range(n_layers):
        d = torch.load(Path(path) / f"layer_{l:02d}.pt", map_location="cpu")
        for g in GROUPS:
            out[(l, g)] = load_Q(d["in"][g]["Q"], device).half()
    return out


def load_out_bases(path, layers, device) -> dict:
    out = {}
    for l in layers:
        d = torch.load(Path(path) / f"layer_{l:02d}.pt", map_location="cpu")
        for m in MODULES:
            out[(l, m)] = load_Q(d["out"][m]["Q"], device).half()
    return out


def user_marker(tok) -> list[int]:
    return tok("<|im_start|>user\n", add_special_tokens=False).input_ids


def span_mask(input_ids: torch.Tensor, attention_mask: torch.Tensor, marker: list[int], end: int | None = None,
              span: str = "user") -> torch.Tensor:
    """(B, T) bool: tokens from the first user-content token (after the last `<|im_start|>user\\n`) to column `end`
    (inclusive; default the last column, t_post under left padding). span='all' keeps every real token."""
    B, T = input_ids.shape
    end = T - 1 if end is None else end
    cols = torch.arange(T, device=input_ids.device)
    if span == "all":
        return attention_mask.bool() & (cols <= end)
    m = torch.tensor(marker, device=input_ids.device)
    mask = torch.zeros(B, T, dtype=torch.bool, device=input_ids.device)
    for b in range(B):
        hits = (input_ids[b].unfold(0, len(m), 1) == m).all(-1).nonzero()
        assert len(hits), "no user turn marker in the prompt"
        start = int(hits[-1]) + len(m)
        mask[b, start:end + 1] = True
    return mask & attention_mask.bool()


@torch.inference_mode()
def input_coverage(model, tok, texts: list[str], Q_in: dict, batch: int = 8, span: str = "user") -> dict:
    """{"c": (N,) mean over the 144 inputs, "per_input": (N, L*4) per-input token means, "keys": [(l, g)],
    "tok_sd": (N,) spread of the per-token mean-over-inputs coverage (C9 pitfall check)}."""
    from ec.model import build_batch
    keys = sorted(Q_in)
    marker = user_marker(tok)
    rows, sds = [], []
    for s in range(0, len(texts), batch):
        enc, _, _ = build_batch(tok, texts[s:s + batch])
        enc = enc.to(model.device)
        mask = span_mask(enc.input_ids, enc.attention_mask, marker, span=span)
        per = {}
        handles = []

        def make(k):
            def hook(mod, inp, out):
                z = inp[0]
                r = ratio(z.reshape(-1, z.shape[-1]), Q_in[k]).reshape(z.shape[:2])
                per[k] = r
            return hook

        for k in keys:
            l, g = k
            handles.append(module(model, l, OWNER[g]).register_forward_hook(make(k)))
        try:
            model(**enc)
        finally:
            for h in handles:
                h.remove()
        R = torch.stack([per[k] for k in keys], -1)                     # (B, T, n_inputs)
        n = mask.sum(1).clamp_min(1)
        rows.append(((R * mask[..., None]).sum(1) / n[:, None]).cpu())
        tok_mean = R.mean(-1)                                           # per token, mean over inputs
        mu = (tok_mean * mask).sum(1) / n
        sds.append((((tok_mean - mu[:, None]) ** 2 * mask).sum(1) / n).sqrt().cpu())
    per_input = torch.cat(rows)
    return {"c": per_input.mean(1), "per_input": per_input, "keys": keys, "tok_sd": torch.cat(sds)}


@torch.inference_mode()
def calib_mass(model, demos, Q_in: dict) -> dict:
    """C9 check: per input, sum ||Q^T z||^2 / sum ||z||^2 over every token of the calibration demos (the tokens
    the bases were built on). Equals 1 - trailing mass >= 1 - b up to fp16 storage of Q."""
    num = {k: 0.0 for k in Q_in}
    den = {k: 0.0 for k in Q_in}
    handles = []

    def make(k):
        def hook(mod, inp, out):
            z = inp[0].reshape(-1, inp[0].shape[-1]).float()
            num[k] += float((z @ Q_in[k].float()).pow(2).sum()) if Q_in[k].shape[1] else 0.0
            den[k] += float(z.pow(2).sum())
        return hook

    for k in Q_in:
        handles.append(module(model, k[0], OWNER[k[1]]).register_forward_hook(make(k)))
    try:
        dev = next(model.parameters()).device
        for ids in demos:
            model(input_ids=ids.to(dev))
    finally:
        for h in handles:
            h.remove()
    return {k: num[k] / den[k] for k in Q_in}


def output_coverage(model, tok, prompts: list[str], responses: list[str], Q_out: dict) -> torch.Tensor:
    """(N,) c_out: mean over modules of the mean over tokens (user span through the response) of
    ||Q_out^T g||^2 / ||g||^2, g = gradient at the module output of the summed cross-entropy of the response.
    Model frozen with input grads enabled. Q_out may cover a subset of layers (call per layer chunk)."""
    from ec.model import chat_text
    keys = sorted(Q_out)
    marker = torch.tensor(user_marker(tok))
    dev = next(model.parameters()).device
    out = []
    for p, r in zip(prompts, responses):
        pi = tok(chat_text(tok, p), add_special_tokens=False).input_ids
        ri = tok(r + tok.eos_token, add_special_tokens=False).input_ids
        ids = torch.tensor([pi + ri], device=dev)
        hits = (ids[0].cpu().unfold(0, len(marker), 1) == marker).all(-1).nonzero()
        start = int(hits[-1]) + len(marker)
        acc = {}
        handles = []

        def make(k):
            def fwd(mod, inp, o):
                def bwd(g):
                    x = g[0, start:-1].float()                  # last position has no target
                    x = x[x.norm(dim=-1) > 0]                   # tokens no loss flows through carry no gradient: skip
                    acc[k] = ratio(x, Q_out[k]).mean().item() if len(x) else float("nan")
                o.register_hook(bwd)
            return fwd

        for k in keys:
            handles.append(module(model, *k).register_forward_hook(make(k)))
        try:
            logits = model(input_ids=ids).logits[0, :-1].float()
            tgt = ids[0, 1:].clone()
            tgt[: len(pi) - 1] = -100                                   # loss on the refusal tokens only
            torch.nn.functional.cross_entropy(logits, tgt, ignore_index=-100, reduction="sum").backward()
        finally:
            for h in handles:
                h.remove()
        vals = [v for v in acc.values() if v == v]                      # drop non-finite (fp16 overflow) modules
        out.append(sum(vals) / len(vals) if vals else float("nan"))
    return torch.tensor(out)
