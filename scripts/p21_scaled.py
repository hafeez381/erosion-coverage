"""P21, P22 / jobs 12, 13: the plain main run's adapter times one factor, so its norm equals a defence's. CPU, no training.

python scripts/p21_scaled.py --work work                              ->  atml-g17/ec-runs/j12-scaled-plain/final.pt
python scripts/p21_scaled.py --work work --match dualnull_generic    ->  atml-g17/ec-runs/j13-scaled-to-dualnull/final.pt
Then: python scripts/evaluate.py --run <name>. If it refuses as often as the defence, the defence adds nothing beyond a
smaller update. The norm is the Frobenius norm of the whole change to the weights: s B A, minus s B0 A0 for Dual-Null,
whose balanced-SVD start moves part of W into the adapter.
"""
import argparse
import json
from pathlib import Path

import torch

from ec.config import HUB_RUNS, JOBS, ROOT, fetch_final, job
from ec.train.checkpoint import push


def update_norm(fin: dict) -> float:
    """sqrt(sum over projections of ||s (B A - B0 A0)||_F^2), through small Gram matrices (B0 A0 = 0 without an init)."""
    sq = 0.0
    for k, (A, B) in fin["adapter"].items():
        A, B = A.double(), B.double()
        if fin["init"] is not None:
            A0, B0 = (x.double() for x in fin["init"][k])
            A, B = torch.cat([A, A0]), torch.cat([B, -B0], dim=1)
        sq += float(((B.T @ B) * (A @ A.T)).sum())
    return fin["scale"] * sq ** 0.5


def scaled(plain: dict, target_norm: float) -> tuple[dict, float]:
    c = target_norm / update_norm(plain)
    return {**plain, "adapter": {k: (A, B * c) for k, (A, B) in plain["adapter"].items()}}, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", default="safelora", choices=["safelora", "dualnull_generic"], help="defence whose norm is the target")
    ap.add_argument("--work", default="work")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()
    src, ref, name = job("plain"), JOBS[a.match], JOBS["scaled" if a.match == "safelora" else "scaled_dualnull"]
    load = lambda r: torch.load(fetch_final(r, a.work), map_location="cpu", weights_only=False)
    plain, safe = load(src), load(ref)
    assert plain["init"] is None and plain["adapter"].keys() == safe["adapter"].keys()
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
