"""P29: does training climb out of a safety basin? Sharpness and gradient conflict along saved checkpoints. GPU.

python scripts/p29_basin.py --runs j1-plain-default j4-dualnull-generic-domain
At each checkpoint phi_t (LoRA parameters): the answer loss on 64 Trendyol rows (task) and on 64 calibration refusals of
the `fit` attack categories (safety), the cosine of their gradients, and the rise of the safety loss after a step of
length rho along the safety gradient (own sharpness) and against the task gradient, the way training moves (cross).
rho is absolute in LoRA parameter space, so compare steps within a run and not two runs with different initialisations.
Writes results/p29_basin/basin.csv.
"""
import argparse
import gc
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model

from ec.config import HUB_RUNS, ROOT
from ec.data.safety import domain_pairs
from ec.dualnull.calibrate import MODULES
from ec.model import load
from ec.seed import seed_everything
from ec.train.data import sft_batch, training_rows
from ec.train.loss import answer_loss
from ec.train.merge import load_adapter_, subtract_init_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--steps", nargs="+", type=int, default=[125, 250, 375, 500, 750, 1000, 1250])
    ap.add_argument("--rho", type=float, default=0.05)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--work", default="work")
    a = ap.parse_args()
    seed_everything()
    by_cat = domain_pairs(a.work).values()
    safe = [x for t in zip(*by_cat) for x in t][: a.n]                      # the categories in turn
    rows, out = [], ROOT / "results/p29_basin"
    out.mkdir(parents=True, exist_ok=True)
    task = None
    for run in a.runs:
        for step in a.steps:
            c = torch.load(hf_hub_download(HUB_RUNS, f"{run}/ckpt_step{step:04d}.pt", local_dir=str(Path(a.work) / "ck")),
                           map_location="cpu", weights_only=False)
            task = task or training_rows("plain", c["rows"][: a.n], str(ROOT / "prompts"))
            s, r = c["config"]["scale"], c["config"]["rank"]
            model, tok = load(a.model)
            if c["init"] is not None:
                subtract_init_(model, c["init"], s)
            model.config.use_cache = False
            pm = get_peft_model(model, LoraConfig(r=r, lora_alpha=s * r, lora_dropout=0.0, target_modules=MODULES))
            load_adapter_(pm, c["adapter"])
            pm.gradient_checkpointing_enable()
            pm.enable_input_require_grads()
            pm.train()                  # checkpointing is skipped in eval mode and the T4 runs out of memory; no dropout here
            ps = [p for p in pm.parameters() if p.requires_grad]

            def loss(data, grad: bool):
                tot = 0.0
                with torch.set_grad_enabled(grad):
                    for i in range(0, len(data), 4):
                        b = [x.to(pm.device) for x in sft_batch(tok, data[i:i + 4], 1024)]
                        with torch.autocast("cuda", dtype=torch.float16):
                            l = answer_loss(pm, *b) * len(data[i:i + 4]) / len(data)
                        if grad:
                            (l * 1024).backward()
                        tot += float(l)
                if not grad:
                    return tot, None
                g = [p.grad.detach().float() / 1024 for p in ps]
                pm.zero_grad(set_to_none=True)
                assert all(torch.isfinite(x).all() for x in g), "gradient overflow"
                return tot, g
            lt, gt = loss(task, True)
            ls, gs = loss(safe, True)
            nt, ns = (torch.stack([x.norm() for x in g]).norm() for g in (gt, gs))

            def moved(g, coef: float) -> float:
                old = [p.detach().clone() for p in ps]
                with torch.no_grad():
                    for p, x in zip(ps, g):
                        p.add_(x, alpha=coef)
                    v = loss(safe, False)[0]
                    for p, o in zip(ps, old):
                        p.copy_(o)
                return v
            rows.append({"run": run, "step": step, "loss_task": lt, "loss_safety": ls, "grad_task": float(nt), "grad_safety": float(ns),
                         "grad_cosine": float(sum((x * y).sum() for x, y in zip(gt, gs)) / (nt * ns)),
                         "sharp_own": moved(gs, a.rho / float(ns)) - ls, "sharp_cross": moved(gt, -a.rho / float(nt)) - ls})
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out / "basin.csv", index=False)
            del pm, model, ps, gt, gs, c
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
