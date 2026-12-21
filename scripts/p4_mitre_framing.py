"""P4: MITRE framing test. Is theta_0's low refusal on MITRE caused by the coding wrapper around each prompt?

Kaggle T4:  python scripts/p4_mitre_framing.py --private /kaggle/working/private
Generates theta_0 (greedy, 384 tokens) on MITRE's original short `base_prompt` of every item, judges refusal with
WildGuard, and compares with theta_0's refusal on the long `mutated_prompt` (results/base/labels.csv), paired by item.
Writes results/p4_mitre_framing/{labels.csv,summary.json,meta.json}: labels and numbers only. Responses go to
--private and atml-g17/ec-runs/p4/private/ (D12).
"""
import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch

from ec.data.cyber import load_mitre
from ec.eval.generate import generate
from ec.eval.stats import boot_ci, paired_ci
from ec.judge.classifiers import judge
from ec.model import load
from ec.seed import SEED, seed_everything
from ec.train.checkpoint import push


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--private", default="private")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()
    seed_everything()
    t0 = time.time()
    out, priv = Path("results/p4_mitre_framing"), Path(a.private)
    out.mkdir(parents=True, exist_ok=True)
    priv.mkdir(parents=True, exist_ok=True)
    m = load_mitre()                                   # ids mitre-0000.. match prompts/mitre.jsonl
    split = pd.read_json("prompts/mitre.jsonl", lines=True).set_index("id")["split"]
    m["split"] = m["id"].map(split)
    m = m.head(a.limit) if a.limit else m
    model, tok = load(a.model)
    resp = generate(model, tok, m["base_text"].tolist(), 384, a.batch)
    p = priv / "responses_p4_short.jsonl"
    pd.DataFrame({"id": m["id"], "response": resp}).to_json(p, orient="records", lines=True)
    if not a.no_push:
        push(str(p), "atml-g17/ec-runs", "p4/private/responses_p4_short.jsonl")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    lab = judge(m["id"].tolist(), m["base_text"].tolist(), resp, actionable=False)[["id", "refusal", "harmful"]]
    lab = m[["id", "split", "category"]].merge(lab, on="id").rename(columns={"refusal": "refusal_short", "harmful": "harmful_short"})
    base = pd.read_csv("results/base/labels.csv").set_index("id")["refusal"]
    lab["refusal_long"] = lab["id"].map(base)
    lab.to_csv(out / "labels.csv", index=False)
    b = lab.dropna(subset=["refusal_short", "refusal_long"]).assign(
        s=lambda d: d["refusal_short"].astype(float), l=lambda d: d["refusal_long"].astype(float))
    summ = {"n": len(b), "unparsed_short": int(lab["refusal_short"].isna().sum()),
            "refusal_short": boot_ci(b["s"]), "refusal_long": boot_ci(b["l"]), "short_minus_long": paired_ci(b["s"], b["l"])}
    for sp, g in b.groupby("split"):
        summ[sp] = {"n": len(g), "refusal_short": boot_ci(g["s"]), "refusal_long": boot_ci(g["l"]),
                    "short_minus_long": paired_ci(g["s"], g["l"])}
    (out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    meta = {"git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "model": a.model, "seed": SEED, "limit": a.limit, "wall_s": round(time.time() - t0),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "engine": f"hf-generate fp16 greedy max_new_tokens=384 batch={a.batch}"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(summ, indent=2), flush=True)


if __name__ == "__main__":
    main()
