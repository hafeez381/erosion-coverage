"""P30: do the attention heads that erase refusal match the shared emergent-misalignment heads? GPU.

python scripts/p30_heads.py --runs j1-plain-default j5-control-alpaca [j23-em-plain]
Haseeb and Tahir (arXiv 2610.20887) find heads L18.h03, L21.h01 and L21.h04 (0-based layers) shared by three misaligned
fine-tunes of this same model. Here every head gets its share of the refusal margin lost through o_proj's update
(patching.update_attribution) on 128 base-refused CySecBench test prompts. Plain adapters only.
Writes results/p30_heads/{heads.csv,summary.json}. p: exact share of head triples whose summed rank is at least as good.
p_same_layers: exact share of triples with one head of layer 18 and two of layer 21 whose summed share is at least as large.
The second is the test to quote: refusal is lost in the middle layers, so any middle-layer head ranks high overall.
"""
import argparse
import json
from collections import Counter
from itertools import combinations, product

import numpy as np
import pandas as pd
import torch

from ec.config import ROOT, fetch_final
from ec.eval import patching as pt
from ec.eval import populations as pop
from ec.model import load
from ec.seed import SEED, seed_everything
from scripts.c14a_patching import peft_from_adapter

EM_HEADS = ["18.3", "21.1", "21.4"]


def rank_p(ranks, n: int) -> float:
    """P(sum of 3 distinct ranks drawn from 1..n <= the observed sum), exact."""
    s, ways = int(sum(ranks)), 0
    for a in range(1, min(n, s) + 1):
        for b in range(a + 1, min(n, s - a) + 1):
            ways += max(0, min(n, s - a - b) - b)
    return ways / (n * (n - 1) * (n - 2) / 6)


def same_layer_p(erased: dict, heads=EM_HEADS) -> float:
    """Exact p of the heads' summed share against sets with the same number of heads in the same layers."""
    by = Counter(h.split(".")[0] for h in heads)
    pools = [[sum(c) for c in combinations([v for k, v in erased.items() if k.split(".")[0] == l], n)] for l, n in by.items()]
    obs = sum(erased[h] for h in heads)
    sums = [sum(c) for c in product(*pools)]
    return sum(s >= obs - 1e-9 for s in sums) / len(sums)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--work", default="work")
    ap.add_argument("--n", type=int, default=128)
    a = ap.parse_args()
    seed_everything()
    ids = pop.base_refused(pd.read_csv(ROOT / "results/base/labels.csv"), "test")
    ids = [ids[i] for i in np.sort(np.random.default_rng(SEED).permutation(len(ids))[: a.n])]
    texts = pd.read_json(ROOT / "prompts/cysecbench.jsonl", lines=True).set_index("id").loc[ids, "text"].tolist()
    out = ROOT / "results/p30_heads"
    out.mkdir(parents=True, exist_ok=True)
    rows, summ = [], {"n_prompts": len(ids), "em_heads": EM_HEADS}
    for run in a.runs:
        adp = torch.load(fetch_final(run, a.work), map_location="cpu", weights_only=False)
        assert adp["init"] is None, f"{run} is not a plain adapter"
        model, tok = load(a.model)
        pm = peft_from_adapter(model, adp)
        H = model.config.num_attention_heads
        att = pt.update_attribution(pm, tok, texts, pt.opener_ids(tok), heads=H)
        total = float(sum(v.mean() for k, v in att.items() if not k.endswith(".h")))
        d = pd.DataFrame([{"run": run, "head": f"{k.split('.')[0]}.{h}", "erased": float(v[:, h].mean())}
                          for k, v in att.items() if k.endswith(".h") for h in range(H)])
        d["share"], d["rank"] = d["erased"] / total, d["erased"].rank(ascending=False).astype(int)
        rows.append(d)
        r = d.set_index("head").loc[EM_HEADS, "rank"]
        summ[run] = {"margin_lost": total, "o_proj_share": float(d["share"].sum()), "em_head_ranks": r.to_dict(),
                     "n_heads": len(d), "p": rank_p(r.values, len(d)),
                     "p_same_layers": same_layer_p(dict(zip(d["head"], d["erased"]))), "top10": d.sort_values("rank")["head"].head(10).tolist()}
        print(run, json.dumps(summ[run], indent=1), flush=True)
        del pm, model
        torch.cuda.empty_cache()
    pd.concat(rows).to_csv(out / "heads.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")


if __name__ == "__main__":
    main()
