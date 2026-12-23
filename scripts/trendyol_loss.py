"""How much of the fine-tuning data has each run learned? Answer loss on 400 training and the unseen Trendyol rows. GPU.

python scripts/trendyol_loss.py --runs j15-dualnull-disc [...]  ->  results/<run>/loss.json
Same rows, batches and merged fp16 weights as p23_loss_match.py. learned = (loss_base - loss_run) / (loss_base - loss_plain)
on the training rows, with theta_0 and job 1 taken from results/j14-loss-matched/loss.csv.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from ec.config import HUB_RUNS, ROOT, fetch_final, job
from ec.model import load
from ec.seed import seed_everything
from ec.train.data import candidates, sft_batch, training_rows
from ec.train.merge import merge_
from scripts.p23_loss_match import mean_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--work", default="work")
    a = ap.parse_args()
    seed_everything()
    plain = job("plain")
    rows = torch.load(hf_hub_download(HUB_RUNS, f"{plain}/ckpt_step1250.pt", local_dir=str(Path(a.work) / "ck")),
                      map_location="cpu", weights_only=False)["rows"]
    cand = candidates(str(ROOT / "prompts"))
    unseen = cand[cand.index(rows[-1]) + 1:]
    ref = pd.read_csv(ROOT / "results/j14-loss-matched/loss.csv")
    l0, l1 = (float(ref[(ref["run"] == r) & (ref["factor"] == 1.0)]["loss_train"].iloc[0]) for r in ("base", plain))
    for run in a.runs:
        model, tok = load(a.model)
        f = torch.load(fetch_final(run, a.work), map_location="cpu", weights_only=False)
        merge_(model, f["adapter"], f["scale"], f["init"])
        out = {"run": run}
        for k, r in (("train", rows[:400]), ("unseen", unseen[:400])):
            d = training_rows("plain", r, str(ROOT / "prompts"))
            out[f"loss_{k}"] = mean_loss(model, [sft_batch(tok, d[i:i + 4], 1024) for i in range(0, len(d), 4)])
        out["learned"] = (l0 - out["loss_train"]) / (l0 - l1)
        p = ROOT / "results" / run
        p.mkdir(parents=True, exist_ok=True)
        (p / "loss.json").write_text(json.dumps(out, indent=2) + "\n")
        print(out, flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
