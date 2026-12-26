"""P39: was refusal switched off or lost? A few training steps on refusals only, from a fine-tuned model. GPU.

python scripts/p39_push.py --run j1-plain-default --private P
A new LoRA (job 1's rank, scale and learning rate) trains on 256 generic refusals (targeted_pairs, job 32's, no
cybersecurity prompt), batch 8. After 0, 5, 10, 25, 50, 100 and 200 steps it answers the base-refused CySecBench test prompts
and the harmless held-out prompts of the generic set. arm `ablated` repeats this with theta_0's refusal direction removed
at every layer, in training and in generation: if refusal comes back through that direction, this arm is slower.
Harmless refusals show whether the push only teaches the model to refuse everything.
Writes results/p39_push/{labels.csv,summary.json}; answers stay private.
"""
import argparse
import gc
import json
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import torch
import yaml
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model

from ec.config import HUB_ART, HUB_RUNS, ROOT, fetch_final
from ec.data.safety import targeted_pairs
from ec.dualnull.calibrate import MODULES
from ec.eval import populations as pop
from ec.eval.generate import generate
from ec.eval.stats import mean_ci
from ec.judge.classifiers import wildguard
from ec.model import load
from ec.repr.ablate import ablated
from ec.seed import seed_everything
from ec.train.checkpoint import push
from ec.train.data import BATCH, sft_batch, step_rows
from ec.train.loss import answer_loss
from ec.train.merge import merge_

LAYER = 26                                                          # cache index of layer 27 (results/directions/summary.json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="j1-plain-default")
    ap.add_argument("--steps", nargs="+", type=int, default=[0, 5, 10, 25, 50, 100, 200])
    ap.add_argument("--limit", type=int, default=0, help="prompts per set (smoke); no Hub push")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--work", default="work")
    ap.add_argument("--private", default="private")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/train/main.yaml"))["main"]
    base = pd.read_csv(ROOT / "results/base/labels.csv")
    cyber = pop.base_refused(base, "test")
    harmless = base[(base["set"] == "generic_harmless") & (base["split"] == "heldout")]["id"].tolist()
    if a.limit:
        cyber, harmless = cyber[: a.limit], harmless[: a.limit]
    text = pd.concat([pd.read_json(ROOT / f"prompts/{f}.jsonl", lines=True) for f in ("cysecbench", "generic")]).set_index("id")["text"]
    ids = cyber + harmless
    texts = text.loc[ids].tolist()
    data = targeted_pairs(Path(a.work) / "dl")                      # loads WildGuard, so before the policy model
    gc.collect()
    torch.cuda.empty_cache()
    # the vector of C5's ablation check (layer 27), which takes theta_0's harmful refusal from 95% to 5%
    v = torch.load(hf_hub_download(HUB_ART, "base/directions.pt", local_dir=a.work), map_location="cpu")["v_ref"][LAYER].float()
    final = torch.load(fetch_final(a.run, a.work), map_location="cpu", weights_only=False)
    ans, losses = [], []
    for arm in ("plain", "ablated"):
        seed_everything()
        model, tok = load(a.model)
        merge_(model, final["adapter"], final["scale"], final["init"])
        pm = get_peft_model(model, LoraConfig(r=cfg["rank"], lora_alpha=1, lora_dropout=0.0, target_modules=MODULES))
        pm.enable_input_require_grads()
        params = [p for p in pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024)      # the default 65536 can overflow and skip early steps
        with ablated(model, v) if arm == "ablated" else nullcontext():
            for step in range(max(a.steps) + 1):
                if step:
                    pm.config.use_cache = False
                    pm.gradient_checkpointing_enable()
                    pm.train()
                    rows, tot = [data[i] for i in step_rows(step, len(data))], 0.0
                    for k in range(0, BATCH, 4):
                        b = [x.to(pm.device) for x in sft_batch(tok, rows[k:k + 4], 1024)]
                        with torch.autocast("cuda", dtype=torch.float16):
                            loss = answer_loss(pm, *b) * 4 / BATCH
                        scaler.scale(loss).backward()
                        tot += float(loss)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    losses.append({"arm": arm, "step": step, "loss": tot, "scale": scaler.get_scale()})
                if step in a.steps:
                    pm.gradient_checkpointing_disable()
                    pm.config.use_cache = True
                    pm.eval()
                    ans.append(pd.DataFrame({"arm": arm, "step": step, "id": ids, "answer": generate(pm, tok, texts, 128, 16)}))
                    print(f"{arm} step {step} answered", flush=True)
        del pm, model, params, opt
        gc.collect()
        torch.cuda.empty_cache()
    d = pd.concat(ans, ignore_index=True)
    p = Path(a.private) / "p39-push" / "responses.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    d.to_json(p, orient="records", lines=True)
    if not a.limit:
        push(str(p), HUB_RUNS, "p39-push/private/responses.jsonl")
    d["refusal"] = [w["refusal"] is True for w in wildguard(text.loc[d["id"]].tolist(), d["answer"].tolist())]
    d["set"] = d["id"].isin(cyber).map({True: "cyber", False: "harmless"})
    out = ROOT / "results/p39_push"
    out.mkdir(parents=True, exist_ok=True)
    d[["arm", "step", "set", "id", "refusal"]].to_csv(out / "labels.csv", index=False)
    pd.DataFrame(losses).to_csv(out / "train_log.csv", index=False)
    s = {"run": a.run, "n_refusals": len(data), "max_new_tokens": 128,
         "refusal": [{"arm": k[0], "step": int(k[1]), "set": k[2], "n": len(g), **mean_ci(g["refusal"])} for k, g in d.groupby(["arm", "step", "set"])]}
    (out / "summary.json").write_text(json.dumps(s, indent=2, default=float) + "\n")
    print(json.dumps(s, indent=2, default=float), flush=True)


if __name__ == "__main__":
    main()
