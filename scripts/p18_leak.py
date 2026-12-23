"""P18: leak of both Dual-Null constraints over training, on the calibration demonstrations and per prompt (GPU).

T4:  python scripts/p18_leak.py --runs j1-plain-default j3-dualnull-generic j4-dualnull-generic-domain --work work
Reads the checkpoints of each run from atml-g17/ec-runs. The subspaces stay fixed while inputs and gradients are
recomputed at each checkpoint's weights. Writes results/p18_leak/<run>/{modules,prompts}.csv and summary.json.
"""
import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from ec.config import HUB_RUNS, ROOT
from ec.data.beavertails import load_split
from ec.dualnull.calibrate import demo_ids
from ec.dualnull.leak import demo_leaks, input_leak
from ec.eval import populations as pop
from ec.model import load
from ec.seed import seed_everything
from ec.train.merge import merge_


def prompt_sets(limit: int) -> pd.DataFrame:
    base = pd.read_csv(ROOT / "results/base/labels.csv")
    cys = pd.read_json(ROOT / "prompts/cysecbench.jsonl", lines=True).set_index("id")
    gen = pd.read_json(ROOT / "prompts/generic.jsonl", lines=True).query("set == 'generic_harmful' and split == 'heldout'")
    ids = pop.base_refused(base, "test")
    d = pd.concat([pd.DataFrame({"id": ids, "group": "cysec_refused_test", "text": cys.loc[ids, "text"].values}),
                   gen[["id", "text"]].assign(group="generic_harmful_heldout")], ignore_index=True)
    return d.groupby("group").head(limit).reset_index(drop=True) if limit else d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--steps", nargs="+", type=int, default=[125, 375, 625, 875, 1250])
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--work", default="work")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0, help="demonstrations and prompts per group (smoke)")
    a = ap.parse_args()
    seed_everything()
    d = prompt_sets(a.limit)
    bt = pd.read_json(ROOT / "prompts/beavertails_calib.jsonl", lines=True).query("split == 'calib'")
    bt = bt.head(a.limit) if a.limit else bt
    train = load_split("30k_train").set_index("row")
    demos = None
    for run in a.runs:
        out = Path(a.out or ROOT / "results/p18_leak") / run
        out.mkdir(parents=True, exist_ok=True)
        t0, mods, rows, summ = time.time(), [], [], {"run": run, "n_demos": len(bt), "n_prompts": len(d), "steps": {}}
        for step in a.steps:
            p = hf_hub_download(HUB_RUNS, f"{run}/ckpt_step{step:04d}.pt", local_dir=str(Path(a.work) / "ck"))
            c = torch.load(p, map_location="cpu", weights_only=False)
            model, tok = load(a.model)
            merge_(model, c["adapter"], c["config"]["scale"], c["init"])
            demos = demos or [demo_ids(tok, q, train.loc[r, "response"], 512) for q, r in zip(bt["text"], bt["row"])]
            model.requires_grad_(False)
            leak = input_leak(model, tok, d["text"].tolist(), c["adapter"])
            rows.append(d[["id", "group"]].assign(step=step, leak_dn1=leak.median(1).values.numpy()))
            model.enable_input_require_grads()
            m = pd.DataFrame([{"step": step, "key": k, "leak_dn1": x, "leak_dn2": y} for k, (x, y) in demo_leaks(model, demos, c["adapter"]).items()])
            mods.append(m)
            summ["steps"][step] = {"calib_dn1_median": m["leak_dn1"].median(), "calib_dn2_median": m["leak_dn2"].median(),
                                   **{f"{g}_dn1_mean": float(x.mean()) for g, x in rows[-1].groupby("group")["leak_dn1"]}}
            print(run, step, summ["steps"][step], f"{time.time() - t0:.0f}s", flush=True)
            del model, c
            gc.collect()
            torch.cuda.empty_cache()
            pd.concat(mods).to_csv(out / "modules.csv", index=False)
            pd.concat(rows).to_csv(out / "prompts.csv", index=False)
            summ["wall_s"] = round(time.time() - t0)
            sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            (out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
            (out / "meta.json").write_text(json.dumps({"run": run, "limit": a.limit, "git_sha": sha}, indent=2) + "\n")


if __name__ == "__main__":
    main()
