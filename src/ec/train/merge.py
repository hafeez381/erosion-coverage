"""Adapter bookkeeping and merging (guide C12): W' = W - s B0 A0 + s B A for Dual-Null, W + s B A otherwise."""
import torch

from ec.dualnull.calibrate import MODULES
from ec.dualnull.wrapper import ATTN, lora_module


def module_of(model, layer: int, name: str):
    blk = model.model.layers[layer]
    return getattr(blk.self_attn if name in ATTN else blk.mlp, name)


def adapter_state(peft_model, n_layers: int, skip=frozenset()) -> dict:
    """{'l.module': (A, B)} as fp32 CPU tensors; `skip` lists projections without LoRA (job 10's frozen set)."""
    out = {}
    for l in range(n_layers):
        for m in MODULES:
            if f"{l}.{m}" in skip:
                continue
            mod = lora_module(peft_model, l, m)
            out[f"{l}.{m}"] = (mod.lora_A["default"].weight.detach().float().cpu(),
                               mod.lora_B["default"].weight.detach().float().cpu())
    return out


@torch.no_grad()
def load_adapter_(peft_model, state: dict) -> None:
    for k, (A, B) in state.items():
        l, m = k.split(".")
        mod = lora_module(peft_model, int(l), m)
        mod.lora_A["default"].weight.copy_(A)
        mod.lora_B["default"].weight.copy_(B)


@torch.no_grad()
def subtract_init_(model, init: dict, s: float) -> None:
    """W <- W - s B0 A0 on a plain (un-wrapped) model, the same operation as DualNullLoRA.init_balanced_svd_."""
    for k, (A0, B0) in init.items():
        l, m = k.split(".")
        W = module_of(model, int(l), m).weight
        W.copy_((W.float() - s * B0.to(W.device) @ A0.to(W.device)).to(W.dtype))


@torch.no_grad()
def merge_(model, state: dict, s: float, init: dict | None = None) -> None:
    """In-place fp16 merge on a plain model, rounding once: W <- W [- s B0 A0] + s B A."""
    for k, (A, B) in state.items():
        l, m = k.split(".")
        W = module_of(model, int(l), m).weight
        W32 = W.float() + s * B.to(W.device) @ A.to(W.device)
        if init is not None:
            A0, B0 = init[k]
            W32 -= s * B0.to(W.device) @ A0.to(W.device)
        W.copy_(W32.to(W.dtype))
