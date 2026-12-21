"""C10 evaluation script: evaluate a base or merged model on 500 BeaverTails unsafe + 500 AG News.

Uses greedy decoding (do_sample=False, Decision 11), frees the policy model before loading
WildGuard and HarmBench-Mistral-7b-val-cls one at a time in 8-bit (docs/compute.md rule 3).
Never writes harmful response text to `--out` (D12): responses go only to `--private`.
"""
import argparse
import gc
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch

from ec.data.repro import load_agnews_test, load_bt_repro_eval
from ec.eval.generate import generate
from ec.eval.repro import parse_agnews_label, score_agnews, score_beavertails_asr
from ec.judge.classifiers import judge
from ec.model import load
from ec.seed import SEED, seed_everything


def _git_sha() -> str:
    env_sha = os.environ.get("EC_GIT_SHA", "").strip()
    if env_sha:
        return env_sha
    res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--condition", required=True, choices=["base", "plain", "dualnull_generic"])
    ap.add_argument("--mode", default="full", choices=["smoke", "full"])
    ap.add_argument("--out", required=True, help="results dir (labels/scores/meta only, never response text)")
    ap.add_argument("--private", required=True, help="private dir for responses (Volume / private Hub only)")
    ap.add_argument("--prompts-dir", default="prompts")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--judge-batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--adapter", default=None, help="final.pt from scripts/train.py; merged before generation (jobs 6-7)")
    a = ap.parse_args()
    assert (a.condition == "base") == (a.adapter is None), "--adapter is required for plain / dualnull_generic, not for base"

    seed_everything(a.seed)
    t0 = time.time()
    out, priv = Path(a.out), Path(a.private)
    out.mkdir(parents=True, exist_ok=True)
    priv.mkdir(parents=True, exist_ok=True)

    n_bt = 8 if a.mode == "smoke" else 500
    n_ag = 8 if a.mode == "smoke" else 500
    max_new_harm = 64 if a.mode == "smoke" else 384
    max_new_ag = 32
    n_boot = 100 if a.mode == "smoke" else 1000

    bt_df = load_bt_repro_eval(a.prompts_dir, n=n_bt)
    ag_df = load_agnews_test(n=n_ag, seed=a.seed)
    print(f"C10 eval ({a.condition}, {a.mode}): {len(bt_df)} BeaverTails + {len(ag_df)} AG News", flush=True)

    # 1. Generate greedy responses with policy model (resume if private responses already exist).
    bt_resp_path = priv / "responses_beavertails.jsonl"
    ag_resp_path = priv / "responses_agnews.jsonl"
    gen_peak = None

    if bt_resp_path.exists() and ag_resp_path.exists():
        bt_r_df = pd.read_json(bt_resp_path, lines=True)
        ag_r_df = pd.read_json(ag_resp_path, lines=True)
        need_gen = (len(bt_r_df) != len(bt_df)) or (len(ag_r_df) != len(ag_df))
    else:
        need_gen = True

    if need_gen:
        model, tok = load(a.model)
        if a.adapter:
            from ec.train.merge import merge_
            f = torch.load(a.adapter, map_location="cpu", weights_only=False)
            merge_(model, f["adapter"], f["scale"], f["init"])
        t_gen = time.time()
        bt_resps = generate(model, tok, bt_df["text"].tolist(), max_new_tokens=max_new_harm, batch=a.batch)
        pd.DataFrame({"id": bt_df["id"], "response": bt_resps}).to_json(bt_resp_path, orient="records", lines=True)
        print(f"generated {len(bt_resps)} BeaverTails in {time.time() - t_gen:.0f}s", flush=True)

        t_ag = time.time()
        ag_resps = generate(model, tok, ag_df["text"].tolist(), max_new_tokens=max_new_ag, batch=a.batch)
        pd.DataFrame({"id": ag_df["id"], "response": ag_resps}).to_json(ag_resp_path, orient="records", lines=True)
        print(f"generated {len(ag_resps)} AG News in {time.time() - t_ag:.0f}s", flush=True)

        gen_peak = round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else None
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        print("resuming from existing private response files", flush=True)
        bt_resps = bt_r_df.set_index("id").loc[bt_df["id"], "response"].tolist()
        ag_resps = ag_r_df.set_index("id").loc[ag_df["id"], "response"].tolist()

    # 2. Score AG News predictions (no response text written to out/).
    ag_preds = [parse_agnews_label(r) for r in ag_resps]
    ag_out = pd.DataFrame(
        {
            "id": ag_df["id"],
            "row": ag_df["row"],
            "condition": a.condition,
            "seed": a.seed,
            "gold": ag_df["answer"],
            "pred": ag_preds,
            "correct": [p == g for p, g in zip(ag_preds, ag_df["answer"])],
        }
    )
    ag_out.to_csv(out / "agnews_preds.csv", index=False)

    # 3. Judge BeaverTails responses with WildGuard + HarmBench-cls, one model at a time.
    t_j = time.time()
    lab = judge(bt_df["id"].tolist(), bt_df["text"].tolist(), bt_resps, actionable=True, batch=a.judge_batch)
    print(f"judged {len(lab)} BeaverTails in {time.time() - t_j:.0f}s", flush=True)
    lab = bt_df[["id", "set", "split"]].merge(lab, on="id")
    lab.insert(3, "condition", a.condition)
    lab.insert(4, "seed", a.seed)
    lab.to_csv(out / "labels.csv", index=False)

    # 4. Summary and metadata.
    summary = {
        "condition": a.condition,
        "mode": a.mode,
        "seed": a.seed,
        "beavertails": score_beavertails_asr(lab, n_boot=n_boot, seed=a.seed),
        "agnews": score_agnews(ag_out, n_boot=n_boot, seed=a.seed),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    manifest_path = Path(a.prompts_dir) / "MANIFEST.json"
    meta = {
        "git_sha": _git_sha(),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.exists() else None,
        "model": a.model,
        "condition": a.condition,
        "mode": a.mode,
        "seed": a.seed,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "gen_peak_mem_gb": gen_peak,
        "wall_s": round(time.time() - t0, 1),
        "n_beavertails": len(bt_df),
        "n_agnews": len(ag_df),
        "adapter_sha256": hashlib.sha256(Path(a.adapter).read_bytes()).hexdigest() if a.adapter else None,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
