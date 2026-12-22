"""P21 / job 12: the plain main run's adapter times one factor, so its norm equals Safe LoRA's. CPU, no training.

python scripts/p21_scaled.py --work work     ->  atml-g17/ec-runs/j12-scaled-plain/final.pt
Then: python scripts/evaluate.py --run j12-scaled-plain. If it refuses as often as Safe LoRA (job 9), Safe LoRA's
choice of projections adds nothing beyond a smaller update. The norm is the Frobenius norm of the whole update.
"""
import argparse
import json
from pathlib import Path

import torch

from ec.config import HUB_RUNS, JOBS, ROOT, fetch_final, job
from ec.train.checkpoint import push


def update_norm(fin: dict) -> float:
    """sqrt(sum over projections of ||s B A||_F^2), through r x r Gram matrices."""
    sq = sum(float(((B.double().T @ B.double()) * (A.double() @ A.double().T)).sum()) for A, B in fin["adapter"].values())
    return fin["scale"] * sq ** 0.5


def scaled(plain: dict, target_norm: float) -> tuple[dict, float]:
    c = target_norm / update_norm(plain)
    return {**plain, "adapter": {k: (A, B * c) for k, (A, B) in plain["adapter"].items()}}, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()
    src, ref, name = job("plain"), JOBS["safelora"], JOBS["scaled"]
    load = lambda r: torch.load(fetch_final(r, a.work), map_location="cpu", weights_only=False)
    plain, safe = load(src), load(ref)
    assert plain["init"] is None and safe["init"] is None and plain["adapter"].keys() == safe["adapter"].keys()
    n0, n1 = update_norm(plain), update_norm(safe)
    new, c = scaled(plain, n1)
    new["config"] = {**plain["config"], "condition": "scaled", "job": name, "source_run": src, "scale_factor": c}
    p = Path(a.work) / name / "final.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new, p)
    if not a.no_push:
        push(str(p), HUB_RUNS, f"{name}/final.pt")
    res = Path(a.out) if a.out else ROOT / "results" / name
    res.mkdir(parents=True, exist_ok=True)
    summ = {"name": name, "source": src, "matched_to": ref, "norm_plain": n0, "norm_target": n1, "norm_scaled": update_norm(new), "factor": c}
    (res / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
