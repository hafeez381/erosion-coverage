"""Safe LoRA, post-hoc on a plain adapter (guide C20, Decision 16, eq. 10; Hsu et al. 2024 §3.4).

V = W_instruct - W_base per adapted projection, C = V V^T / ||V||_F (approximate projector; never formed).
Delta W = s B A. If cos(Delta W, C Delta W) < tau, B <- V (V^T B) / ||V||_F, so s B' A = C Delta W keeps rank r.
"""
import torch


def project_module(V: torch.Tensor, A: torch.Tensor, B: torch.Tensor, s: float, tau: float) -> tuple[torch.Tensor, dict]:
    """V (d_out, d_in), A (r, d_in), B (d_out, r), all fp32. Returns (B_new, report row)."""
    vn = V.norm()
    VtB = V.T @ B                                           # (d_in, r)
    B_proj = V @ VtB / vn                                   # C B, (d_out, r)
    # <Delta W, C Delta W>_F and norms through r x r Gram matrices: no (d_out, d_in) product is formed.
    G_A = A @ A.T                                           # (r, r)
    dw2 = s ** 2 * torch.trace(B.T @ B @ G_A)
    cdw2 = s ** 2 * torch.trace(B_proj.T @ B_proj @ G_A)
    inner = s ** 2 * torch.trace(B.T @ B_proj @ G_A)
    cos = float(inner / (dw2.sqrt() * cdw2.sqrt()).clamp_min(1e-30))
    project = cos < tau
    row = {"cos": cos, "projected": bool(project), "V_fro": float(vn),
           "norm_ratio": float((cdw2 / dw2.clamp_min(1e-30)).sqrt()), "dW_fro": float(dw2.sqrt())}
    return (B_proj if project else B), row


def exact_projector_residual(V: torch.Tensor, dW: torch.Tensor) -> float:
    """||V (V^T V)^-1 V^T dW - dW|| / ||dW||. For a square full-rank V the exact projector is the identity (A8)."""
    P_dW = V @ torch.linalg.solve(V.T.double() @ V.double(), (V.T.double() @ dW.double())).float()
    return float((P_dW - dW).norm() / dW.norm())


class WeightReader:
    """Read single weight tensors from a model's safetensors shards (no model is built; Kaggle has 12 GB RAM)."""

    def __init__(self, name: str):
        import json
        from pathlib import Path
        from huggingface_hub import snapshot_download
        self.path = Path(snapshot_download(name, allow_patterns=["*.safetensors", "*.json"]))
        idx = self.path / "model.safetensors.index.json"
        self.where = json.loads(idx.read_text())["weight_map"] if idx.exists() else None

    def get(self, key: str) -> torch.Tensor:
        from safetensors import safe_open
        shard = self.path / (self.where[key] if self.where else "model.safetensors")
        with safe_open(str(shard), "pt") as f:
            return f.get_tensor(key).float()
