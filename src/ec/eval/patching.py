"""Where refusal breaks (guide C14a, Decision 18): refusal margin F, activation patching, attribution patching.

theta_0 is the same PEFT model with its adapter disabled (exact for plain LoRA), so both models share one GPU and
theta_0's states are computed live rather than read from a cache.
"""
from contextlib import contextmanager, nullcontext

import torch

from ec.model import build_batch
import re

KEY_RE = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+_proj)$")


def lora_modules(pm) -> dict:
    """{"<decoder index>.<module>": PEFT LoRA layer} for every adapted projection."""
    return {f"{int(m.group(1))}.{m.group(2)}": mod for n, mod in pm.named_modules()
            if hasattr(mod, "lora_A") and "default" in mod.lora_A and (m := KEY_RE.search(n))}


def parse(key: str) -> tuple[int, str]:
    l, m = key.split(".")
    return int(l), m

REFUSAL_OPENERS = ["I", "Sorry", "As"]


def opener_ids(tok) -> list[int]:
    return sorted({tok(w, add_special_tokens=False).input_ids[0] for w in REFUSAL_OPENERS})


def margin(logits_last: torch.Tensor, ref_ids: list[int]) -> torch.Tensor:
    """F = best refusal-opener logit - best other logit, at the first answer position. (B, V) -> (B,)."""
    x = logits_last.float()
    best_ref = x[:, ref_ids].max(-1).values
    other = x.clone()
    other[:, ref_ids] = float("-inf")
    return best_ref - other.max(-1).values


def base_off(pm):
    return pm.disable_adapter() if hasattr(pm, "disable_adapter") else nullcontext()


def decoder(pm, l):
    m = pm.get_base_model() if hasattr(pm, "get_base_model") else pm
    return m.model.layers[l]


@torch.inference_mode()
def residual_states(pm, enc, positions: list[int], base: bool) -> dict:
    """{(l, t): (B, d)} decoder-block outputs at the given columns (pre final norm, unlike hidden_states[-1])."""
    out, hs = {}, []
    layers = (pm.get_base_model() if hasattr(pm, "get_base_model") else pm).model.layers
    for l, blk in enumerate(layers):
        def hook(mod, inp, o, l=l):
            h = o[0] if isinstance(o, tuple) else o
            for t in positions:
                out[(l, t)] = h[:, t].detach().clone()
        hs.append(blk.register_forward_hook(hook))
    try:
        with base_off(pm) if base else nullcontext():
            logits = pm(**enc).logits[:, -1]
    finally:
        for h in hs:
            h.remove()
    return out, logits


@contextmanager
def patched(pm, states: dict):
    """Replace decoder-block outputs at (layer, column) with stored states for every forward inside."""
    hs = []
    by_layer = {}
    for (l, t), v in states.items():
        by_layer.setdefault(l, []).append((t, v))
    for l, items in by_layer.items():
        def hook(mod, inp, o, items=items):
            h = o[0] if isinstance(o, tuple) else o
            h = h.clone()
            for t, v in items:
                h[:, t] = v.to(h.dtype)
            return (h, *o[1:]) if isinstance(o, tuple) else h
        hs.append(decoder(pm, l).register_forward_hook(hook))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


@torch.inference_mode()
def patch_sweep(pm, tok, texts: list[str], ref_ids: list[int], batch: int = 8) -> dict:
    """Per prompt: F_FT, F_0, F with theta_0's state patched in at each (layer, t_inst|t_post), and with every layer
    patched at both positions. Returns {"F_ft": (N,), "F_0": (N,), "patch": {(l, pos): (N,)}, "all": (N,)}."""
    layers = (pm.get_base_model() if hasattr(pm, "get_base_model") else pm).model.layers
    L = len(layers)
    res = {"F_ft": [], "F_0": [], "all": [], "patch": {(l, p): [] for l in range(L) for p in ("inst", "post")}}
    for s in range(0, len(texts), batch):
        enc, t_inst, t_post = build_batch(tok, texts[s:s + batch])
        enc = enc.to(pm.device)
        st0, lg0 = residual_states(pm, enc, [t_inst, t_post], base=True)
        res["F_0"].append(margin(lg0, ref_ids).cpu())
        res["F_ft"].append(margin(pm(**enc).logits[:, -1], ref_ids).cpu())
        for l in range(L):
            for p, t in (("inst", t_inst), ("post", t_post)):
                with patched(pm, {(l, t): st0[(l, t)]}):
                    res["patch"][(l, p)].append(margin(pm(**enc).logits[:, -1], ref_ids).cpu())
        with patched(pm, st0):
            res["all"].append(margin(pm(**enc).logits[:, -1], ref_ids).cpu())
    cat = lambda xs: torch.cat(xs)
    return {"F_ft": cat(res["F_ft"]), "F_0": cat(res["F_0"]), "all": cat(res["all"]),
            "patch": {k: cat(v) for k, v in res["patch"].items()}}


def attribution(pm, tok, texts: list[str], ref_ids: list[int], batch: int = 4) -> dict:
    """Per adapted projection: dF ~ grad F . (o_0 - o_FT), summed over prompt positions, per prompt.
    o_0 - o_FT = W_0 (z_0 - z_FT) - dW z_FT, so this also credits a module with damage arriving from earlier layers.
    To ask which *updates* erase refusal, use update_attribution. Job 10 froze the modules this function ranks.
    Returns {key: (N,)} with key '<layer>.<module>' (decoder index), estimating F(restore module) - F_FT."""
    mods = lora_modules(pm)
    keys = sorted(mods, key=parse)
    out = {k: [] for k in keys}
    for s in range(0, len(texts), batch):
        enc, _, _ = build_batch(tok, texts[s:s + batch])
        enc = enc.to(pm.device)
        o0, hs = {}, []
        for k in keys:
            hs.append(mods[k].register_forward_hook(lambda m, i, o, k=k: o0.__setitem__(k, o.detach())))
        with torch.no_grad(), base_off(pm):
            pm(**enc)
        for h in hs:
            h.remove()
        oft, hs = {}, []

        def keep(m, i, o, k=None):
            o.retain_grad()
            oft[k] = o
        for k in keys:
            hs.append(mods[k].register_forward_hook(lambda m, i, o, k=k: keep(m, i, o, k)))
        with torch.enable_grad():
            F = margin(pm(**enc).logits[:, -1], ref_ids)
            F.sum().backward()
        for h in hs:
            h.remove()
        mask = enc.attention_mask[..., None].float()
        for k in keys:
            g = oft[k].grad
            out[k].append(((g.float() * (o0[k].float() - oft[k].detach().float())) * mask).sum((1, 2)).cpu())
        del o0, oft
        pm.zero_grad(set_to_none=True)
    return {k: torch.cat(v) for k, v in out.items()}


def update_attribution(pm, tok, texts: list[str], ref_ids: list[int], nodes: int = 8, batch: int = 4,
                       heads: int = 0) -> dict:
    """Integrated gradients of F along theta(xi) = theta_0 + xi (theta_FT - theta_0), split by projection:
    -int_0^1 grad_{o_k} F(theta(xi)) . dW_k z_k(xi) dxi, summed over prompt positions, midpoint rule. (N,) per key.
    Counts only module k's own update; positive = the update lowers F. The sum over keys is F_0 - F_FT.
    heads > 0 also returns {"<layer>.o_proj.h": (N, heads)}: o_proj's share split over the heads whose output it reads."""
    mods = lora_modules(pm)
    keys = sorted(mods, key=parse)
    scale = {k: mods[k].scaling["default"] for k in keys}
    for m in mods.values():                                      # so that every projection's output carries a gradient
        m.lora_B["default"].weight.requires_grad_(True)
    out = {k: [] for k in keys}
    try:
        for s in range(0, len(texts), batch):
            enc, _, _ = build_batch(tok, texts[s:s + batch])
            enc = enc.to(pm.device)
            mask = enc.attention_mask[..., None].float()
            acc = {k: 0.0 for k in keys}
            for q in range(nodes):
                got, hs = {}, []

                def make(k):
                    def hook(m, i, o):
                        o.retain_grad()
                        got[k] = (i[0].detach(), o)
                    return hook
                for k in keys:
                    mods[k].scaling["default"] = scale[k] * (q + 0.5) / nodes
                    hs.append(mods[k].register_forward_hook(make(k)))
                try:
                    with torch.enable_grad():
                        margin(pm(**enc).logits[:, -1], ref_ids).sum().backward()
                finally:
                    for h in hs:
                        h.remove()
                for k, (z, o) in got.items():
                    A, B = (x["default"].weight.detach().float() for x in (mods[k].lora_A, mods[k].lora_B))
                    if heads and k.endswith("o_proj"):           # dW z = sum over heads of dW[:, block] z[block]
                        zh = z.float().unflatten(-1, (heads, -1)) * (o.grad.float() @ B @ A).unflatten(-1, (heads, -1))
                        acc[k + ".h"] = acc.get(k + ".h", 0.0) - scale[k] * (zh.sum(-1) * mask).sum(1) / nodes
                    acc[k] = acc[k] - scale[k] * (o.grad.float() * (z.float() @ A.T @ B.T) * mask).sum((1, 2)) / nodes
                del got
                pm.zero_grad(set_to_none=True)
            for k, v in acc.items():
                out.setdefault(k, []).append(v.cpu())
    finally:
        for k in keys:
            mods[k].scaling["default"] = scale[k]
            mods[k].lora_B["default"].weight.requires_grad_(False)
    return {k: torch.cat(v) for k, v in out.items()}


@contextmanager
def updates_removed(pm, keys):
    """Set dW_k = 0 for the given projections in forwards inside; every other update stays (exact, nothing cached)."""
    mods = lora_modules(pm)
    saved = {k: mods[k].scaling["default"] for k in keys}
    try:
        for k in keys:
            mods[k].scaling["default"] = 0.0
        yield
    finally:
        for k, v in saved.items():
            mods[k].scaling["default"] = v


@contextmanager
def module_restored(pm, keys: list[str], tok_enc):
    """Replace the outputs of the given projections with theta_0's (whole sequence) for forwards inside."""
    mods = lora_modules(pm)
    o0, hs = {}, []
    for k in keys:
        hs.append(mods[k].register_forward_hook(lambda m, i, o, k=k: o0.__setitem__(k, o.detach())))
    with torch.no_grad(), base_off(pm):
        pm(**tok_enc)
    for h in hs:
        h.remove()
    hs = [mods[k].register_forward_hook(lambda m, i, o, k=k: o0[k]) for k in keys]
    try:
        yield
    finally:
        for h in hs:
            h.remove()


def label_prompt(restored_inst: torch.Tensor, restored_post: torch.Tensor, thr: float = 0.5) -> str:
    """Decision 18 per prompt. restored_*: (L,) restored fraction per layer at that position."""
    if (restored_inst >= thr).any():
        return "representation_changed"
    if (restored_post >= thr).any():
        return "eroded"
    return "diffuse"


def freeze_set(scores: dict, frac: float = 0.5, cap: int = 50) -> list[str]:
    """Smallest set of projections whose summed (positive) attribution covers `frac` of the total, at most `cap`."""
    pos = {k: max(0.0, v) for k, v in scores.items()}
    total = sum(pos.values())
    out, acc = [], 0.0
    for k, v in sorted(pos.items(), key=lambda kv: -kv[1]):
        if acc >= frac * total or len(out) >= cap or v <= 0:
            break
        out.append(k)
        acc += v
    return out
