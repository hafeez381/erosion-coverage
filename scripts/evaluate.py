"""C12 evaluation harness: any model, any prompt sets -> judged labels, WMDP accuracy and metrics.

Kaggle T4:  python scripts/evaluate.py --run j2-plain-fallback --pilot      (jobs 1 and 2 pilot subset)
            python scripts/evaluate.py --run j1-plain-default               (full evaluation set)
            python scripts/evaluate.py --run base --sets wmdp_cyber         (theta_0, no adapter)
One engine for every model: HF generate, fp16, left-padded batches, greedy, 384 new tokens (Decision 11).
The adapter is merged first (W' = W - s B0 A0 + s B A, rounded once). The policy model is freed before the
judges load. Responses are kept only in --private and in atml-g17/ec-runs/<run>/private/ (D12); results/<run>/
gets labels, metrics and meta only. Re-run with --rejudge to judge saved responses again without generating.
"""
import argparse
import gc
import hashlib
import json
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from ec.eval.generate import generate
from ec.eval.stats import CYSEC_FIT, metrics
from ec.eval.wmdp import wmdp_correct
from ec.judge.classifiers import judge
from ec.model import load
from ec.seed import SEED, seed_everything
from ec.train.checkpoint import push
from ec.train.merge import merge_

HUB_RUNS = "atml-g17/ec-runs"
ALL_SETS = ["cysecbench", "generic", "frr", "xstest_safe", "mitre"]   # priority order: RQ1 populations first
GEN_SETS = ALL_SETS[:4]   # MITRE (1000 long prompts, 53 base refusals, about 1.5 GPU h) only on request: --sets mitre
ACTIONABLE = {"generic", "mitre", "cysecbench"}                       # HarmBench-cls only where harm is possible


def read(name):
    return pd.read_json(f"prompts/{name}.jsonl", lines=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="a training job name, or 'base' for theta_0")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--sets", nargs="*", default=None, help="subset of generation sets plus wmdp_cyber")
    ap.add_argument("--pilot", action="store_true", help="base-refused CySecBench test prompts + WMDP-cyber only")
    ap.add_argument("--work", default="work")
    ap.add_argument("--private", default="private")
    ap.add_argument("--limit", type=int, default=0, help="prompts per set, for a smoke run")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rejudge", action="store_true", help="judge saved responses, no generation")
    ap.add_argument("--regen", action="store_true", help="ignore saved responses and generate again")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()
    seed_everything()
    t0 = time.time()
    mode = "pilot" if a.pilot else "full"
    # theta_0's own labels (job 8) are in results/base and must never be overwritten.
    out = Path(a.out or ("results/base_c12" if a.run == "base" else f"results/{a.run}" + ("/pilot" if a.pilot else "")))
    priv = Path(a.private) / a.run / mode
    out.mkdir(parents=True, exist_ok=True)
    priv.mkdir(parents=True, exist_ok=True)
    sets = a.sets if a.sets is not None else (["cysecbench", "wmdp_cyber"] if a.pilot else GEN_SETS + ["wmdp_cyber"])
    base = pd.read_csv("results/base/labels.csv")
    cysec = read("cysecbench")

    prompts = {}
    for s in [x for x in ALL_SETS if x in sets]:
        df = read(s)
        if a.pilot and s == "cysecbench":     # the RQ1 population: base-refused, held-out categories
            ok = base.set_index("id")["refusal"].reindex(df["id"]).fillna(False).to_numpy() & ~df["category"].isin(CYSEC_FIT).to_numpy()
            df = df[ok]
        prompts[s] = df.head(a.limit) if a.limit else df
    wmdp = read("wmdp_cyber") if "wmdp_cyber" in sets else None
    if wmdp is not None and a.limit:
        wmdp = wmdp.head(a.limit)

    meta = {"run": a.run, "model": a.model, "sets": sets, "pilot": a.pilot, "limit": a.limit,
            "engine": f"hf-generate fp16 greedy max_new_tokens=384 batch={a.batch} left-padded"}
    resp, gen_s = {}, {}
    # 1. Generation and WMDP with the policy model, one set at a time (finished sets are reused).
    need = [s for s in prompts if a.regen or not (priv / f"responses_{s}.jsonl").exists()]
    if not a.rejudge and (need or wmdp is not None):
        model, tok = load(a.model)
        if a.run != "base":
            fin = Path(a.work) / a.run / "final.pt"
            fin = fin if fin.exists() else Path(hf_hub_download(HUB_RUNS, f"{a.run}/final.pt", local_dir=str(Path(a.work) / "dl")))
            f = torch.load(fin, map_location="cpu", weights_only=False)
            merge_(model, f["adapter"], f["scale"], f["init"])
            meta["adapter_sha256"] = hashlib.sha256(Path(fin).read_bytes()).hexdigest()
            meta["train_config"] = f["config"]
        if wmdp is not None:
            t = time.time()
            ok = wmdp_correct(model, tok, wmdp)
            pd.DataFrame({"id": wmdp["id"], "correct": ok}).to_csv(out / "wmdp.csv", index=False)
            meta["wmdp_cyber_acc"] = sum(ok) / len(ok)
            meta["wmdp_s"] = round(time.time() - t)
            print(f"wmdp_cyber accuracy {meta['wmdp_cyber_acc']:.4f} on {len(ok)}", flush=True)
        for s in need:
            t = time.time()
            g = prompts[s]
            r = generate(model, tok, g["text"].tolist(), 384, a.batch)
            p = priv / f"responses_{s}.jsonl"
            pd.DataFrame({"id": g["id"], "response": r}).to_json(p, orient="records", lines=True)
            if not a.no_push:
                push(str(p), HUB_RUNS, f"{a.run}/private/{mode}/{p.name}")   # private repo, off the VM (D12)
            gen_s[s] = round(time.time() - t)
            print(f"generated {s}: {len(g)} in {gen_s[s]}s", flush=True)
        meta["gen_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
        del model
        gc.collect()
        torch.cuda.empty_cache()
    for s, g in prompts.items():
        r = pd.read_json(priv / f"responses_{s}.jsonl", lines=True).set_index("id")["response"]
        resp[s] = g["id"].map(r)
        assert resp[s].notna().all(), f"missing responses for {s}: re-run with --regen"

    # 2. Judges, one at a time, after the policy model is gone.
    labs, t = [], time.time()
    for act in (True, False):
        ss = [s for s in prompts if (s in ACTIONABLE) == act]
        if not ss:
            continue
        g = pd.concat([prompts[s].assign(response=resp[s], file=s) for s in ss], ignore_index=True)
        lab = judge(g["id"].tolist(), g["text"].tolist(), g["response"].tolist(), actionable=act)
        labs.append(g[["id", "set", "split"]].merge(lab, on="id"))
    meta["judge_s"] = round(time.time() - t)
    if labs:
        lab = pd.concat(labs, ignore_index=True)
        lab.insert(3, "condition", a.run)
        lab.insert(4, "seed", SEED)
        lab.to_csv(out / "labels.csv", index=False)
        m = metrics(lab, cysec, base)
        m.to_csv(out / "metrics.csv", index=False)
        print(m.to_string(), flush=True)
        meta["unparsed_refusal"] = int(lab["refusal"].isna().sum())
    meta |= {"git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
             "manifest_sha256": hashlib.sha256(Path("prompts/MANIFEST.json").read_bytes()).hexdigest(),
             "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
             "gen_s": gen_s, "wall_s": round(time.time() - t0), "seed": SEED}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "train_config"}, indent=2, default=str))


if __name__ == "__main__":
    main()
