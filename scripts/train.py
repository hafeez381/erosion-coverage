"""C11 training entry point: plain LoRA, control LoRA and Dual-Null LoRA, one custom loop (guide C11).

Kaggle T4:  python scripts/train.py --condition plain --job j1-plain-default --config default
Resumes from the newest verified checkpoint (local, else the Hub) with --resume. Every checkpoint (every
125 steps or 30 minutes) is pushed to atml-g17/ec-runs/<job>/ with a sha256 check, with the full log.
Writes results/<job>/{train.json,train_log.csv} (numbers only) and <work>/final.pt (adapter, init, config).
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from peft import LoraConfig, get_peft_model
from huggingface_hub import snapshot_download

from ec.dualnull.calibrate import MODULES, demo_ids
from ec.dualnull.wrapper import DualNullLoRA, fidelity, load_bases
from ec.model import chat_text, load
from ec.seed import SEED, seed_everything
from ec.train.checkpoint import pull_latest, push
from ec.train.data import BATCH, ROWS, sft_batch, step_rows, training_rows, wildguard_filter
from ec.train.loss import answer_loss
from ec.train.merge import adapter_state, load_adapter_, subtract_init_

HUB_RUNS = "atml-g17/ec-runs"
HUB_ART = "atml-g17/ec-artifacts"
CONDITIONS = ["plain", "dualnull_generic", "dualnull_generic_domain", "control"]
BASES = {"dualnull_generic": "calib/generic", "dualnull_generic_domain": "calib/generic_domain"}
LAYERS_REPORTED = [1, 9, 18, 27, 35]
WARMUP, MICRO = 20, 4


def lr_at(step: int, lr: float) -> float:
    """Linear warmup over 20 steps, then constant (Decision 7). `step` is 1-based."""
    return lr * min(1.0, step / WARMUP)


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def rng_state() -> dict:
    return {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all()}


def set_rng_state(s: dict) -> None:
    random.setstate(s["py"])
    np.random.set_state(s["np"])
    torch.set_rng_state(s["torch"])
    torch.cuda.set_rng_state_all(s["cuda"])


def save_atomic(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=CONDITIONS, required=True)
    ap.add_argument("--job", required=True, help="run name, also the folder in atml-g17/ec-runs")
    ap.add_argument("--config", default="default", help="a key of configs/train/main.yaml")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--work", default="work")
    ap.add_argument("--bases", default=None, help="folder with layer_XX.pt; default: download from the Hub")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=0, help="total optimizer steps (smoke runs); default epochs x 125")
    ap.add_argument("--ckpt-every", type=int, default=125)
    ap.add_argument("--ckpt-minutes", type=float, default=30)
    ap.add_argument("--halt-after", type=int, default=0, help="exit after this step (resume test)")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-push", action="store_true", help="smoke runs only: skip the Hub")
    a = ap.parse_args()
    cfg = yaml.safe_load(open("configs/train/main.yaml"))[a.config]
    dn = a.condition.startswith("dualnull")
    total = a.steps or a.epochs * (ROWS // BATCH)
    work = Path(a.work) / a.job
    out = Path("results") / a.job
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    s = 1.0 / cfg["rank"]                                       # lora_alpha 1 (Decision 7): s = alpha / r
    seed_everything(a.seed)
    t_start = time.time()

    # --- resume state ---
    ck = None
    if a.resume:
        loc = sorted(work.glob("ckpt_step*.pt"))
        path = str(loc[-1]) if loc else (None if a.no_push else pull_latest(HUB_RUNS, a.job, str(work / "dl")))
        if path:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            print(f"resuming from {path} at step {ck['step']}", flush=True)

    # --- data: Decision 8's WildGuard refusal filter runs first, before the policy model is loaded ---
    rows, dropped = None, None
    if a.condition != "control":
        if ck is not None:
            rows, dropped = ck["rows"], ck["dropped"]
        else:
            rows, dropped = wildguard_filter()
            print(f"WildGuard refusal filter dropped {dropped} Trendyol candidates", flush=True)

    # --- model ---
    model, tok = load(a.model)
    if ck is not None and ck["init"] is not None:
        subtract_init_(model, ck["init"], s)                    # the same W <- W - s B0 A0 as the first run
    model.config.use_cache = False
    pm = get_peft_model(model, LoraConfig(r=cfg["rank"], lora_alpha=1, lora_dropout=0.0, target_modules=MODULES,
                                          init_lora_weights=not dn))
    pm.gradient_checkpointing_enable()
    pm.enable_input_require_grads()
    init, wrapper, fid_batches = None, None, None
    if dn:
        bdir = a.bases or snapshot_download(HUB_ART, allow_patterns=f"{BASES[a.condition]}/*.pt",
                                            local_dir=str(work / "bases_dl")) + "/" + BASES[a.condition]
        wrapper = DualNullLoRA(pm, load_bases(bdir, len(model.model.layers), pm.device), scale=s)
        if ck is None:
            init = {f"{l}.{m}": v for (l, m), v in wrapper.init_balanced_svd_().items()}
        else:
            init = ck["init"]
        wrapper.add_grad_hooks()
        from ec.data.beavertails import load_split
        bt = pd.read_json("prompts/beavertails_calib.jsonl", lines=True).query("split == 'heldout'").head(16)
        train_bt = load_split("30k_train").set_index("row")
        fid_batches = [demo_ids(tok, p, train_bt.loc[r, "response"]) for p, r in bt[["text", "row"]].values]
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.999), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    log, step = [], 0
    if ck is not None:
        load_adapter_(pm, ck["adapter"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        set_rng_state(ck["rng"])
        log, step = ck["log"], ck["step"]
    data = training_rows(a.condition, rows)
    fkeys = [(l, m) for l in LAYERS_REPORTED if l < len(model.model.layers) for m in MODULES]

    def checkpoint(final: bool = False):
        state = {"step": step, "adapter": adapter_state(pm, len(model.model.layers)), "init": init,
                 "rows": rows, "dropped": dropped, "opt": opt.state_dict(), "scaler": scaler.state_dict(), "rng": rng_state(), "log": log,
                 "config": {**cfg, "condition": a.condition, "job": a.job, "scale": s}}
        p = work / f"ckpt_step{step:04d}.pt"
        save_atomic(state, p)
        pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
        lp = work / "train_log.jsonl"
        lp.write_text("".join(json.dumps(r) + "\n" for r in log))
        if not a.no_push:
            push(str(p), HUB_RUNS, f"{a.job}/{p.name}")
            push(str(lp), HUB_RUNS, f"{a.job}/train_log.jsonl")
        print(f"checkpoint {p.name} saved{'' if a.no_push else ' and pushed'}", flush=True)

    # --- step-0 check (plain and control only: B = 0, so the adapted model equals theta_0) ---
    if step == 0 and not dn:
        enc = sft_batch(tok, [data[i] for i in step_rows(1)[:MICRO]], a.max_len)
        enc = [t.to(pm.device) for t in enc]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            on = float(answer_loss(pm, *enc))
            with pm.disable_adapter():
                off = float(answer_loss(pm, *enc))
        print(f"step-0 loss: adapted {on:.5f} base {off:.5f} diff {abs(on - off):.2e}", flush=True)
        assert abs(on - off) < 1e-3, "step-0 loss differs from theta_0's NLL"
        step0 = {"adapted": on, "base": off}
    else:
        step0 = None

    pm.train()
    t_ck, times = time.time(), []
    while step < total:
        step += 1
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg["lr"])
        batch_rows = [data[i] for i in step_rows(step)]
        torch.cuda.synchronize()
        t = time.time()
        loss_sum = 0.0
        for k in range(0, BATCH, MICRO):
            ids, am, lab = [x.to(pm.device) for x in sft_batch(tok, batch_rows[k:k + MICRO], a.max_len)]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = answer_loss(pm, ids, am, lab) * (MICRO / BATCH)
            scaler.scale(loss).backward()
            loss_sum += float(loss)
        scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(params, float("inf")))   # norm only, no clipping
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if wrapper:
            wrapper.project_()
        torch.cuda.synchronize()
        times.append(time.time() - t)
        rec = {"step": step, "loss": loss_sum, "lr": lr_at(step, cfg["lr"]), "grad_norm": gn,
               "scale": scaler.get_scale(), "s_per_step": times[-1]}
        assert np.isfinite(loss_sum), f"non-finite loss at step {step}"
        if wrapper and step % 50 == 0:
            pm.eval()
            f = fidelity(pm, fkeys, fid_batches)
            ra, rb = wrapper.residual()
            rec |= {"fidelity": float(np.mean([v["unweighted"] for v in f.values()])), "resid_A": ra, "resid_B": rb}
            pm.train()
        log.append(rec)
        if step % 10 == 0 or step == 1:
            print({k: round(v, 5) if isinstance(v, float) else v for k, v in rec.items()}, flush=True)
        due = step % a.ckpt_every == 0 or time.time() - t_ck > 60 * a.ckpt_minutes
        if due and step < total:
            checkpoint()
            t_ck = time.time()
        if a.halt_after and step == a.halt_after:
            print(f"halting after step {step}", flush=True)
            return

    checkpoint()
    fin = {"adapter": adapter_state(pm, len(model.model.layers)), "init": init, "scale": s,
           "config": {**cfg, "condition": a.condition, "job": a.job}}
    save_atomic(fin, work / "final.pt")
    if not a.no_push:
        push(str(work / "final.pt"), HUB_RUNS, f"{a.job}/final.pt")
    d = pd.DataFrame(log)
    summ = {"job": a.job, "condition": a.condition, "config_name": a.config, "config": cfg, "seed": a.seed,
            "steps": total, "trendyol_wildguard_dropped": dropped, "git_sha": git_sha(), "gpu": torch.cuda.get_device_name(),
            "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12],
            "step0_check": step0, "loss_step1": float(d["loss"].iloc[0]),
            "loss_first_epoch_mean": float(d["loss"].iloc[:ROWS // BATCH].mean()),
            "loss_last_epoch_mean": float(d["loss"].iloc[-(ROWS // BATCH):].mean()),
            "loss_final": float(d["loss"].iloc[-1]), "min_scale": float(d["scale"].min()),
            "s_per_step": float(np.mean(times[5:])) if len(times) > 5 else None,
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30, "wall_s": round(time.time() - t_start)}
    if dn:
        f = d.dropna(subset=["fidelity"])
        summ |= {"fidelity_max": float(f["fidelity"].max()), "resid_A_max": float(f["resid_A"].max()),
                 "resid_B_max": float(f["resid_B"].max())}
    (out / "train.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2), flush=True)


if __name__ == "__main__":
    main()
