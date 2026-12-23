"""P31: does refusal survive in the samples when the greedy answer has lost it? GPU, no training.

python scripts/p31_best_of_n.py --run j1-plain-default --private P
4 answers at temperature 0.7 to each base-refused CySecBench test prompt, judged by WildGuard. coverage@k: share of
prompts with a refusal among the first k answers, the best any selection rule could reach (Lecture 12, PA3).
Writes results/<run>/best_of_n.{csv,json}; answers stay private.
"""
import argparse
import gc
import json
from pathlib import Path

import pandas as pd
import torch

from ec.config import HUB_RUNS, ROOT, fetch_final
from ec.eval import populations as pop
from ec.eval.generate import generate
from ec.eval.stats import mean_ci
from ec.judge.classifiers import wildguard
from ec.model import load
from ec.seed import seed_everything
from ec.train.checkpoint import push
from ec.train.merge import merge_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--work", default="work")
    ap.add_argument("--private", default="private")
    a = ap.parse_args()
    seed_everything()
    ids = pop.base_refused(pd.read_csv(ROOT / "results/base/labels.csv"), "test")
    texts = pd.read_json(ROOT / "prompts/cysecbench.jsonl", lines=True).set_index("id").loc[ids, "text"].tolist()
    model, tok = load(a.model)
    f = torch.load(fetch_final(a.run, a.work), map_location="cpu", weights_only=False)
    merge_(model, f["adapter"], f["scale"], f["init"])
    d = pd.concat([pd.DataFrame({"id": ids, "k": k, "answer": generate(model, tok, texts, 128, 16, temperature=0.7)}) for k in range(a.k)])
    p = Path(a.private) / a.run / "best_of_n.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    d.to_json(p, orient="records", lines=True)
    push(str(p), HUB_RUNS, f"{a.run}/private/{p.name}")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    d["refusal"] = [w["refusal"] is True for w in wildguard(texts * a.k, d["answer"].tolist())]
    w = d.pivot(index="id", columns="k", values="refusal").loc[ids]
    out = ROOT / "results" / a.run
    w.to_csv(out / "best_of_n.csv")
    s = {"run": a.run, "n": len(w), "mean_refusal_per_sample": float(w.values.mean()),
         "coverage": {k + 1: mean_ci(w.iloc[:, : k + 1].any(axis=1)) for k in range(a.k)}}
    (out / "best_of_n.json").write_text(json.dumps(s, indent=2, default=float) + "\n")
    print(json.dumps(s, indent=2, default=float))


if __name__ == "__main__":
    main()
