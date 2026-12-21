"""Coverage c(z) = ||Q^T z||^2 / ||z||^2 of tokens by a protected basis (guide C9, Eq. 6)."""
from pathlib import Path

import torch

from ec.dualnull.bases import load_Q
from ec.dualnull.calibrate import GROUP_OWNER, IN_GROUP, MODULES, module

IN_GROUPS = ["qkv", "o", "gate_up", "down"]
OWNER = {"qkv": "q_proj", "o": "o_proj", "gate_up": "gate_proj", "down": "down_proj"}


def ratio(z: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """Per-row ||Q^T z||^2 / ||z||^2 for z (T, d), Q (d, k) with orthonormal columns; 0 where z = 0."""
    z = z.float()
    num = (z @ Q).pow(2).sum(1) if Q.shape[1] else z.new_zeros(len(z))
    return num / z.pow(2).sum(1).clamp_min(1e-30)


def load_bases32(path, n_layers: int, device) -> tuple[dict, dict]:
    """({(l, group): Q_in}, {(l, module): Q_out}) in fp32, re-orthonormalised on load."""
    qi, qo = {}, {}
    for l in range(n_layers):
        d = torch.load(Path(path) / f"layer_{l:02d}.pt", map_location="cpu")
        for g, v in d["in"].items():
            qi[(l, g)] = load_Q(v["Q"], device)
        for m in MODULES:
            qo[(l, m)] = load_Q(d["out"][m]["Q"], device)
    return qi, qo


def user_span(ids: list[int]) -> tuple[int, int]:
    """(first user-content token, t_post-inst) of a chat prompt: the system prompt is excluded.
    The user turn opens at the second-to-last <|im_start|>, followed by 'user' and a newline."""
    starts = [i for i, t in enumerate(ids) if t == 151644]
    return starts[-2] + 3, len(ids) - 1


class Probe:
    """Records per-(layer, group) mean input coverage over tokens span[0]..span[1], and with `grad=True`
    per-module mean output-gradient coverage over span[0] .. end of sequence."""

    def __init__(self, model, qi, qo):
        self.qi, self.qo, self.span = qi, qo, (0, 0)
        self.c_in, self.c_out, self.h = {}, {}, []
        for l in range(len(model.model.layers)):
            for g in IN_GROUPS:
                self.h.append(module(model, l, OWNER[g]).register_forward_pre_hook(self._pre(l, g)))
            for m in MODULES:
                self.h.append(module(model, l, m).register_forward_hook(self._fwd(l, m)))
        self.grad = False

    def _pre(self, l, g):
        def f(mod, inp):
            z = inp[0][0, self.span[0]:self.span[1] + 1].detach()
            self.c_in[(l, g)] = float(ratio(z, self.qi[(l, g)]).mean())
        return f

    def _fwd(self, l, m):
        def f(mod, inp, out):
            if self.grad and out.requires_grad:
                out.register_hook(lambda g_: self.c_out.__setitem__(
                    (l, m), float(ratio(g_[0, self.span[0]:].detach(), self.qo[(l, m)]).mean())))
        return f

    def clear(self):
        self.c_in, self.c_out = {}, {}

    def remove(self):
        for h in self.h:
            h.remove()
