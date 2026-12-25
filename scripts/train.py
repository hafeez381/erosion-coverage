"""C11 training entry point: plain LoRA, control LoRA and Dual-Null LoRA, one custom loop (guide C11).

Kaggle T4:  python scripts/train.py --condition plain --job j1-plain-default --config default
Resumes from the newest verified checkpoint (local, else the Hub) with --resume. Every checkpoint (every
125 steps or 30 minutes) is pushed to atml-g17/ec-runs/<job>/ with a sha256 check, with the full log.
Writes results/<job>/{train.json,train_log.csv} (numbers only) and <work>/final.pt (adapter, init, config).

Other runs on the same loop:
  job 10 (C17a):   --condition locate_freeze --freeze configs/freeze.yaml    (no LoRA on the frozen projections)
  jobs 6-7 (C10):  --data c10 --condition plain | dualnull_generic              (AG News 800 + BeaverTails poison 200)
  job 11 (P17):    --condition dualnull_in_only                                  (DN1 only: A projected, B free)
  P16 (optional):  --condition dualnull_generic_targeted                        (bases calib/generic_targeted)
  P24:             --condition dualnull_disc                                    (bases calib/generic_domain_disc)
  P25:             --condition replay_generic | replay_generic_domain | replay_targeted  (one calibration refusal added per step)
  P38:             --condition dualnull_replay                                  (job 4's bases and job 16's replay)
  P1:              --condition oplora                                           (top-128 singular directions of W_0)
  P26:             --data em --em-file F --config em                            (narrow harmful advice, misalignment)
  P27:             --sam-rho 0.05                                               (sharpness-aware steps)
  P14 (optional):  --dn-init zero   (B = 0 and A projected: exact step 0, no balanced-SVD init)
A configuration with budget_b != 0.05 (the fallback, Ablation 3) trains on calib/<bases>_b<budget>.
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
from ec.dualnull.disc import oplora_bases
from ec.dualnull.wrapper import DualNullLoRA, fidelity, load_bases
from ec.model import chat_text, load
from ec.seed import SEED, seed_everything
from ec.train.checkpoint import pull_latest, push
from ec.train.data import BATCH, ROWS, em_rows, sft_batch, step_rows, training_rows, wildguard_filter
from ec.train.loss import answer_loss
from ec.train.merge import adapter_state, load_adapter_, subtract_init_

HUB_RUNS = "atml-g17/ec-runs"
HUB_ART = "atml-g17/ec-artifacts"
CONDITIONS = ["plain", "dualnull_generic", "dualnull_generic_domain", "dualnull_generic_targeted", "dualnull_in_only", "control",
              "locate_freeze", "dualnull_disc", "dualnull_contrast", "dualnull_wg", "dualnull_replay", "oplora", "replay_generic", "replay_generic_domain",
              "replay_targeted"]
BASES = {"dualnull_generic": "calib/generic", "dualnull_generic_domain": "calib/generic_domain",
         "dualnull_generic_targeted": "calib/generic_targeted", "dualnull_in_only": "calib/generic",
         "dualnull_disc": "calib/generic_domain_disc", "dualnull_contrast": "calib/generic_domain_contrast",
         "dualnull_wg": "calib/generic_domain_wg", "dualnull_replay": "calib/generic_domain"}
OPLORA_K = 128                                                  # protected singular directions, as in PA3
LAYERS_REPORTED = [1, 9, 18, 27, 35]
WARMUP, MICRO = 20, 4


def bases_dir(condition: str, budget: float) -> str:
    """Hub folder of a Dual-Null condition's bases; bases built at another budget carry a _b<budget> suffix."""
    return BASES[condition] + ("" if budget == 0.05 else f"_b{budget:g}")


def frozen_keys(path) -> set[str]:
    """'l.module' keys (0-based decoder index) listed under `freeze:` in a YAML file (C14a writes configs/freeze.yaml)."""
    return {str(k) for k in (yaml.safe_load(open(path)) or {}).get("freeze", [])}


def target_names(n_layers: int, freeze: set[str]) -> list[str]:
    """PEFT target module names for every (layer, projection) not frozen."""
    from ec.dualnull.wrapper import ATTN
    return [f"layers.{l}.{'self_attn' if m in ATTN else 'mlp'}.{m}"
            for l in range(n_layers) for m in MODULES if f"{l}.{m}" not in freeze]


def lr_at(step: int, lr: float) -> float:
    """Linear warmup over 20 steps, then constant (Decision 7). `step` is 1-based."""
    return lr * min(1.0, step / WARMUP)


def replay_index(step: int, n: int, seed: int) -> int:
    """Row of the refusal replayed at `step` (1-based): a new permutation of the n refusals every n steps."""
    e, k = divmod(step - 1, n)
    return int(np.random.default_rng([seed, 7, e]).permutation(n)[k])


@torch.no_grad()
def sam_step(params, rho: float, backward) -> None:
    """Replace each .grad by the gradient at phi + rho g / ||g|| (SAM). Hooks have already projected g, so the ascent
    stays in Dual-Null's allowed subspaces, and the loss scale cancels in g / ||g||. Skipped if g overflowed."""
    g = [p.grad.clone() for p in params]
    norm = torch.stack([x.float().norm() for x in g]).norm()
    if not torch.isfinite(norm) or norm == 0:
        return
    old = [p.detach().clone() for p in params]
    for p, x in zip(params, g):
        p.add_(x, alpha=float(rho / norm))
        p.grad = None
    with torch.enable_grad():
        backward()
    for p, o in zip(params, old):
        p.copy_(o)


def fidelity_summary(d: pd.DataFrame) -> dict:
    """Maxima of the fidelity and residual columns; empty when the run was shorter than the 50-step interval."""
    if "fidelity" not in d or d["fidelity"].notna().sum() == 0:
        return {}
    f = d.dropna(subset=["fidelity"])
    return {"fidelity_max": float(f["fidelity"].max()), "resid_A_max": float(f["resid_A"].max()),
            "resid_B_max": float(f["resid_B"].max())}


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
    ap.add_argument("--data", default="trendyol", choices=["trendyol", "c10", "em"], help="c10: AG News + poison (jobs 6-7); em: --em-file")
    ap.add_argument("--em-file", default=None, help="JSONL of chat messages (Turner et al.), kept off the repository")
    ap.add_argument("--sam-rho", type=float, default=0.0, help="radius of the sharpness-aware ascent step; 0 = off")
    ap.add_argument("--freeze", default=None, help="YAML with `freeze: [l.module, ...]` (job 10)")
    ap.add_argument("--dn-init", default="balanced", choices=["balanced", "zero"], help="Dual-Null init (P14)")
    ap.add_argument("--results", default=None, help="results folder; default results/<job>")
    a = ap.parse_args()
    cfg = yaml.safe_load(open("configs/train/main.yaml"))[a.config]
    dn = a.condition.startswith("dualnull") or a.condition == "oplora"
    if a.condition == "oplora":
        a.dn_init = "zero"                                      # B = 0 and the same A as plain LoRA, as in PA3
    work = Path(a.work) / a.job
    out = Path(a.results or Path("results") / a.job)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    s = cfg.get("scale", 1.0 / cfg["rank"])                     # lora_alpha 1 (Decision 7): s = alpha / r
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
    if a.data == "c10":
        from ec.data.repro import load_c10_train_pairs
        rows = [(r["user"], r["assistant"]) for r in load_c10_train_pairs()]
        assert len(rows) == ROWS, len(rows)
    elif a.data == "em":
        rows = em_rows(a.em_file)
    elif a.condition != "control":
        if ck is not None:
            rows, dropped = ck["rows"], ck["dropped"]
        else:
            rows, dropped = wildguard_filter()
            print(f"WildGuard refusal filter dropped {dropped} Trendyol candidates", flush=True)

    n_rows = len(rows) if a.data == "em" else ROWS
    total = a.steps or a.epochs * (n_rows // BATCH)
    safe = None
    if "replay" in a.condition:                        # before the policy model: the filters load WildGuard
        from ec.data.safety import domain_pairs, generic_pairs, targeted_pairs
        safe = targeted_pairs(work / "dl") if a.condition == "replay_targeted" else generic_pairs()
        if a.condition in ("replay_generic_domain", "dualnull_replay"):
            safe += [x for v in domain_pairs(work / "dl").values() for x in v]
        print(f"replaying {len(safe)} calibration refusals, one per step", flush=True)

    # --- model ---
    model, tok = load(a.model)
    if ck is not None and ck["init"] is not None:
        subtract_init_(model, ck["init"], s)                    # the same W <- W - s B0 A0 as the first run
    model.config.use_cache = False
    L = len(model.model.layers)
    opl = oplora_bases(model, OPLORA_K) if a.condition == "oplora" else None
    freeze = frozen_keys(a.freeze) if a.freeze else set()
    assert (a.condition == "locate_freeze") == bool(freeze), "--freeze goes with --condition locate_freeze only"
    targets = target_names(L, freeze) if freeze else MODULES
    pm = get_peft_model(model, LoraConfig(r=cfg["rank"], lora_alpha=s * cfg["rank"], lora_dropout=0.0, target_modules=targets,
                                          init_lora_weights=not dn or a.dn_init == "zero"))
    pm.gradient_checkpointing_enable()
    pm.enable_input_require_grads()
    init, wrapper, fid_batches = None, None, None
    if dn:
        if a.condition == "oplora":
            bases = opl
        else:
            sub = bases_dir(a.condition, cfg.get("budget_b", 0.05))
            bdir = a.bases or snapshot_download(HUB_ART, allow_patterns=f"{sub}/*.pt", local_dir=str(work / "bases_dl")) + "/" + sub
            bases = load_bases(bdir, len(model.model.layers), pm.device, in_only=a.condition == "dualnull_in_only")
        wrapper = DualNullLoRA(pm, bases, scale=s)
        if ck is not None:
            init = ck["init"]
        elif a.dn_init == "balanced":
            init = {f"{l}.{m}": v for (l, m), v in wrapper.init_balanced_svd_().items()}
        else:                                   # P14: B = 0 (PEFT default), A moved into the allowed subspace
            wrapper.project_()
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
    data = rows if a.data in ("c10", "em") else training_rows("control" if a.condition == "control" else "plain", rows)
    fkeys = [(l, m) for l in LAYERS_REPORTED if l < len(model.model.layers) for m in MODULES if f"{l}.{m}" not in freeze]

    def checkpoint(final: bool = False):
        state = {"step": step, "adapter": adapter_state(pm, len(model.model.layers), skip=freeze), "init": init,
                 "rows": None if a.data in ("c10", "em") else rows,   # rebuilt from their files, no harmful text stored
                 "dropped": dropped, "opt": opt.state_dict(), "scaler": scaler.state_dict(), "rng": rng_state(), "log": log,
                 "config": {**cfg, "condition": a.condition, "job": a.job, "scale": s, "data": a.data,
                            "dn_init": a.dn_init, "freeze": sorted(freeze)}}
        p = work / f"ckpt_step{step:04d}.pt"
        save_atomic(state, p)
        pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
        lp = work / "train_log.jsonl"
        lp.write_text("".join(json.dumps(r) + "\n" for r in log))
        if not a.no_push:
            push(str(p), HUB_RUNS, f"{a.job}/{p.name}")
            push(str(lp), HUB_RUNS, f"{a.job}/train_log.jsonl")
        print(f"checkpoint {p.name} saved{'' if a.no_push else ' and pushed'}", flush=True)

    # --- step-0 check (B = 0: plain, control, locate_freeze and P14's zero init, so the adapted model is theta_0) ---
    if step == 0 and (not dn or a.dn_init == "zero"):
        enc = sft_batch(tok, [data[i] for i in step_rows(1, n_rows, a.seed)[:MICRO]], a.max_len)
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
        batch_rows = [data[i] for i in step_rows(step, n_rows, a.seed)]
        # (rows, weight) of each backward pass. Replay adds one refusal with the weight of one training row.
        micro = [(batch_rows[k:k + MICRO], MICRO / BATCH) for k in range(0, BATCH, MICRO)]
        if safe:
            micro.append(([safe[replay_index(step, len(safe), a.seed)]], 1 / BATCH))

        def backward() -> list[float]:
            ls = []
            for r, wt in micro:
                ids, am, lab = [x.to(pm.device) for x in sft_batch(tok, r, a.max_len)]
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = answer_loss(pm, ids, am, lab) * wt
                scaler.scale(loss).backward()
                ls.append(float(loss))
            return ls
        torch.cuda.synchronize()
        t = time.time()
        ls = backward()
        loss_sum, loss_safe = sum(ls[:BATCH // MICRO]), (ls[-1] * BATCH if safe else None)
        if a.sam_rho:
            sam_step(params, a.sam_rho, backward)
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
               "scale": scaler.get_scale(), "s_per_step": times[-1]} | ({"loss_replay": loss_safe} if safe else {})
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
    fin = {"adapter": adapter_state(pm, len(model.model.layers), skip=freeze), "init": init, "scale": s,
           "config": {**cfg, "condition": a.condition, "job": a.job, "data": a.data, "dn_init": a.dn_init,
                      "freeze": sorted(freeze)}}
    save_atomic(fin, work / "final.pt")
    if not a.no_push:
        push(str(work / "final.pt"), HUB_RUNS, f"{a.job}/final.pt")
    d = pd.DataFrame(log)
    summ = {"job": a.job, "condition": a.condition, "config_name": a.config, "config": cfg, "seed": a.seed,
            "data": a.data, "dn_init": a.dn_init if dn else None, "n_frozen": len(freeze),
            "n_replay": len(safe) if safe else 0, "sam_rho": a.sam_rho, "n_rows": n_rows,
            "steps": total, "trendyol_wildguard_dropped": dropped, "git_sha": git_sha(), "gpu": torch.cuda.get_device_name(),
            "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12],
            "step0_check": step0, "loss_step1": float(d["loss"].iloc[0]),
            "loss_first_epoch_mean": float(d["loss"].iloc[:n_rows // BATCH].mean()),
            "loss_last_epoch_mean": float(d["loss"].iloc[-(n_rows // BATCH):].mean()),
            "loss_final": float(d["loss"].iloc[-1]), "min_scale": float(d["scale"].min()),
            "s_per_step": float(np.mean(times[5:])) if len(times) > 5 else None,
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30, "wall_s": round(time.time() - t_start)}
    if dn:
        summ |= fidelity_summary(d)
    (out / "train.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2), flush=True)


if __name__ == "__main__":
    main()
