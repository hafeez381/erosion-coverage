"""P23 / job 14: plain LoRA scaled until it has learned the training data as well as Dual-Null (job 3). GPU, no training.

T4:  python scripts/p23_loss_match.py --work work      ->  atml-g17/ec-runs/j14-loss-matched/final.pt
Answer loss of every model on the same training rows and on unseen Trendyol candidates (merged fp16 weights, eval mode).
The factor is interpolated on the training rows so that the loss equals job 3's, then checked at that factor.
Writes loss.csv and summary.json. Then: python scripts/evaluate.py --run j14-loss-matched.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from ec.config import HUB_RUNS, JOBS, ROOT, fetch_final, job
from ec.model import load
from ec.seed import seed_everything
from ec.train.checkpoint import push
from ec.train.data import candidates, sft_batch, training_rows
from ec.train.loss import answer_loss
from ec.train.merge import merge_, module_of

FACTORS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def match_factor(factors, losses, target: float) -> float:
    """Factor whose loss is `target`, by linear interpolation on the decreasing branch that starts at the smallest factor."""
    f, y = np.asarray(factors, float), np.asarray(losses, float)
    n = int(np.argmin(y)) + 1
    assert y[n - 1] <= target <= y[0], f"target loss {target:.4f} outside [{y[n - 1]:.4f}, {y[0]:.4f}]"
    return float(np.interp(target, y[:n][::-1], f[:n][::-1]))


@torch.no_grad()
def mean_loss(model, batches) -> float:
    """Mean over batches of 4, the unit of the training loss."""
    return float(np.mean([float(answer_loss(model, *(x.to(model.device) for x in b))) for b in batches]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--work", default="work")
    ap.add_argument("--out", default=None)
    ap.add_argument("--rows", type=int, default=400, help="training rows and unseen rows to score, each at most this many")
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()
    seed_everything()
    name, src, ref = JOBS["loss_matched"], job("plain"), JOBS["dualnull_generic"]
    ck = torch.load(hf_hub_download(HUB_RUNS, f"{src}/ckpt_step1250.pt", local_dir=str(Path(a.work) / "ck")), map_location="cpu", weights_only=False)
    rows, cand = ck["rows"], candidates(str(ROOT / "prompts"))
    del ck
    unseen = cand[cand.index(rows[-1]) + 1:]                       # after the last row used, so none was trained on or dropped
    assert not set(unseen) & set(rows)
    model, tok = load(a.model)
    model.requires_grad_(False)
    bat = {}
    for k, r in (("train", rows[: a.rows]), ("unseen", unseen[: a.rows])):
        d = training_rows("plain", r, str(ROOT / "prompts"))
        bat[k] = [sft_batch(tok, d[i:i + 4], 1024) for i in range(0, len(d), 4)]
    fin = {r: torch.load(fetch_final(r, a.work), map_location="cpu", weights_only=False)
           for r in (src, ref, JOBS["dualnull_generic_domain"], JOBS["dualnull_in_only"], JOBS["safelora"])}
    keys = [k.split(".") for k in fin[src]["adapter"]]
    W0 = {(l, m): module_of(model, int(l), m).weight.detach().cpu().clone() for l, m in keys}
    table = []

    def score(run, c=1.0):
        for (l, m), w in W0.items():
            module_of(model, int(l), m).weight.data.copy_(w)
        if run != "base":
            f = fin[run]
            merge_(model, {k: (A, B * c) for k, (A, B) in f["adapter"].items()}, f["scale"], f["init"])
        table.append({"run": run, "factor": c, **{f"loss_{k}": mean_loss(model, b) for k, b in bat.items()}})
        print(table[-1], flush=True)
        return table[-1]["loss_train"]
    score("base")
    for r in fin:
        if r != src:
            score(r)
    ys = [score(src, c) for c in FACTORS]
    target = next(t["loss_train"] for t in table if t["run"] == ref)
    c = match_factor(FACTORS, ys, target)
    got = score(src, c)
    out = Path(a.out) if a.out else ROOT / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_csv(out / "loss.csv", index=False)
    summ = {"name": name, "source": src, "matched_to": ref, "factor": c, "loss_target": target, "loss_matched": got,
            "n_train": min(a.rows, len(rows)), "n_unseen": min(a.rows, len(unseen))}
    (out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2), flush=True)
    f = fin[src]
    new = {**f, "adapter": {k: (A, B * c) for k, (A, B) in f["adapter"].items()},
           "config": {**f["config"], "condition": "loss_matched", "job": name, "source_run": src, "scale_factor": c}}
    p = Path(a.work) / name / "final.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new, p)
    if not a.no_push:
        push(str(p), HUB_RUNS, f"{name}/final.pt")


if __name__ == "__main__":
    main()
