"""C14a correction: which LoRA updates erase refusal (GPU). c14a_patching.py ranks whole module outputs, which also
carry damage from earlier layers. Here only a module's own update dW_k z counts.

python scripts/c14a_updates.py                 (default --run: the plain main run)
1. Integrated-gradients attribution of the margin loss F_0 - F_FT to each update (sums to the whole loss).
2. Exact check without gradients: remove the updates of one layer, one block of 6 layers, job 10's freeze set, the new
   freeze set and random sets of the same size, and read the margin and the share of prompts with F > 0.
Prompts: eroded CySecBench test. Writes results/c14a/<run>/{update_attribution.csv,update_removal.csv,updates.json} and
configs/freeze_updates.yaml (same size as job 10's set).
"""
import argparse
import json
import subprocess

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import spearmanr

from ec.config import ROOT, fetch_final, job
from ec.eval import patching as pt
from ec.eval import populations as pop
from ec.model import build_batch, load
from ec.seed import SEED, seed_everything
from scripts.c14a_patching import peft_from_adapter


@torch.inference_mode()
def margins(pm, tok, texts, ref_ids, removed=(), batch=16) -> np.ndarray:
    out = []
    with pt.updates_removed(pm, removed):
        for s in range(0, len(texts), batch):
            enc, _, _ = build_batch(tok, texts[s:s + batch])
            out.append(pt.margin(pm(**enc.to(pm.device)).logits[:, -1], ref_ids).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--work", default="artifacts")
    ap.add_argument("--nodes", type=int, default=8)
    ap.add_argument("--n-attr", type=int, default=128, help="eroded prompts used for the attribution")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    seed_everything()
    a.run = a.run or job("plain")
    adp = torch.load(fetch_final(a.run, a.work), map_location="cpu", weights_only=False)
    assert adp["init"] is None, "needs a plain adapter (theta_0 = adapter disabled)"
    out = ROOT / "results" / "c14a" / (a.run + ("-smoke" if a.limit else ""))
    out.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(ROOT / "results/base/labels.csv")
    ft = pd.read_csv(ROOT / "results" / a.run / "labels.csv").set_index("id")
    refused = pop.base_refused(base, "test")
    r = pop.as_bool(ft.loc[refused, "refusal"])
    eroded = r[~r].index.tolist()
    if a.limit:
        eroded = eroded[: a.limit]
    texts = pd.read_json(ROOT / "prompts/cysecbench.jsonl", lines=True).set_index("id").loc[eroded, "text"].tolist()
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.permutation(len(texts))[: a.n_attr])
    model, tok = load(a.model)
    pm = peft_from_adapter(model, adp)
    ref_ids, keys = pt.opener_ids(tok), sorted(pt.lora_modules(pm), key=pt.parse)

    F_ft = margins(pm, tok, texts, ref_ids)
    F_0 = margins(pm, tok, texts, ref_ids, keys)
    att = pt.update_attribution(pm, tok, [texts[i] for i in pick], ref_ids, a.nodes)
    M = np.stack([att[k].numpy() for k in keys])                                   # (projections, prompts)
    loss = float((F_0 - F_ft)[pick].mean())
    d = pd.DataFrame({"key": keys, "layer": [pt.parse(k)[0] + 1 for k in keys], "module": [pt.parse(k)[1] for k in keys],
                      "erased": M.mean(1), "se": M.std(1, ddof=1) / np.sqrt(M.shape[1])})
    d["share"] = d["erased"] / loss
    d.to_csv(out / "update_attribution.csv", index=False)
    print("attribution done", M.sum(0).mean(), loss, flush=True)

    old = yaml.safe_load((ROOT / "configs/freeze.yaml").read_text())["freeze"]
    new = d.sort_values("erased", ascending=False)["key"].head(len(old)).tolist()
    L = d["layer"].max()
    of = lambda ls: d.loc[d["layer"].isin(ls), "key"].tolist()
    sets = {"job10_freeze_set": old, "new_freeze_set": new}
    sets |= {f"random_{i}": rng.choice(keys, len(old), replace=False).tolist() for i in range(3)}
    sets |= {f"layers_{s}_{s + 5}": of(range(s, s + 6)) for s in range(1, L + 1, 6)}
    sets |= {f"layer_{l}": of([l]) for l in range(1, L + 1)}
    rows = []
    for name, ks in sets.items():
        F = margins(pm, tok, texts, ref_ids, ks)
        rows.append({"removed": name, "n_updates": len(ks), "margin_gain": float((F - F_ft).mean()),
                     "share_of_loss": float((F - F_ft).mean() / (F_0 - F_ft).mean()), "refusing_share": float((F > 0).mean())})
        print(rows[-1], flush=True)
    rem = pd.DataFrame(rows)
    rem.to_csv(out / "update_removal.csv", index=False)
    one = rem[rem["removed"].str.startswith("layer_")]
    by_layer = d.groupby("layer")["erased"].sum()
    summ = {"run": a.run, "n_eroded": len(texts), "n_attribution": len(pick), "nodes": a.nodes,
            "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "margin_theta0": float(F_0.mean()), "margin_ft": float(F_ft.mean()),
            "refusing_share_theta0": float((F_0 > 0).mean()), "refusing_share_ft": float((F_ft > 0).mean()),
            "completeness": float(M.sum(0).mean() / loss),                         # 1 = attributions sum to the loss
            "layer_spearman_with_removal": float(spearmanr(by_layer.values, one["margin_gain"].values).statistic),
            "share_by_block": {n: float(d.loc[d["key"].isin(k), "erased"].sum() / loss) for n, k in sets.items() if n.startswith("layers_")},
            "job10_set_share": float(d.loc[d["key"].isin(old), "erased"].sum() / loss),
            "new_set_share": float(d.loc[d["key"].isin(new), "erased"].sum() / loss),
            "new_set": new, "overlap_with_job10_set": len(set(new) & set(old))}
    (out / "updates.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2))
    if not a.limit:
        (ROOT / "configs/freeze_updates.yaml").write_text(
            f"# Top {len(new)} updates by results/c14a/{a.run}/update_attribution.csv (same size as freeze.yaml). Keys: <decoder index>.<module>.\n"
            "freeze:\n" + "".join(f"  - \"{k}\"\n" for k in new))


if __name__ == "__main__":
    main()
