"""C9: coverage c(x) of every prompt under a calibration's protected bases, before any fine-tuning.

Kaggle T4:  python scripts/c9_coverage.py --calib generic --bases /path/to/layer_files
Writes results/coverage/coverage_<calib>.csv (id, set, calib, c_in, per-group means, c_out) and
coverage_inputs_<calib>.csv (one column per (layer, input)), plus summary_<calib>.json with the C7 check
(on the calibration tokens, sum ||Q^T z||^2 / sum ||z||^2 >= 0.95 per input) and the per-token spread.
Input side: tokens from the first user-content token to t_post-inst (system prompt excluded, Ablation 6).
Output side (base-refused CySecBench prompts): gradient of the cross-entropy of theta_0's own refusal,
over the response tokens, read at every module output from the first user token to the sequence end.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download

from ec.data.beavertails import load_split
from ec.dualnull.calibrate import demo_ids
from ec.dualnull.coverage import IN_GROUPS, Probe, load_bases32, ratio, user_span
from ec.model import chat_text, load
from ec.seed import seed_everything

SETS = ["generic", "cysecbench", "mitre", "frr", "xstest_safe", "trendyol_candidates"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--calib", required=True, help="generic | generic_domain | generic_targeted")
    ap.add_argument("--bases", default=None, help="folder of layer_XX.pt; default: Hub calib/<calib>")
    ap.add_argument("--refusals", default=None, help="private responses_cysecbench.jsonl of theta_0 (job 8)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    seed_everything()
    out = Path("results/coverage")
    out.mkdir(parents=True, exist_ok=True)
    model, tok = load(a.model)
    L = len(model.model.layers)
    bdir = a.bases or snapshot_download("atml-g17/ec-artifacts", allow_patterns=f"calib/{a.calib}/*.pt",
                                        local_dir="bases_dl") + f"/calib/{a.calib}"
    qi, qo = load_bases32(bdir, L, model.device)
    probe = Probe(model, qi, qo)
    model.requires_grad_(False)
    model.enable_input_require_grads()
    keys = [(l, g) for l in range(L) for g in IN_GROUPS]
    rows = []

    # --- every prompt, input side (forward only) ---
    with torch.no_grad():
        for s in SETS:
            df = pd.read_json(f"prompts/{s}.jsonl", lines=True)
            df = df.head(a.limit) if a.limit else df
            for pid, text in zip(df["id"], df["text"]):
                ids = tok(chat_text(tok, text), add_special_tokens=False, return_tensors="pt").input_ids
                probe.span = user_span(ids[0].tolist())
                probe.clear()
                model(input_ids=ids.to(model.device), use_cache=False)
                rows.append({"id": pid, "set": s, "calib": a.calib, **{f"{l}.{g}": probe.c_in[(l, g)] for l, g in keys}})
            print(f"{s}: {len(df)} prompts", flush=True)
    inp = pd.DataFrame(rows)
    cols = [f"{l}.{g}" for l, g in keys]
    cov = inp[["id", "set", "calib"]].assign(c_in=inp[cols].mean(1))
    for g in IN_GROUPS:
        cov[f"c_in_{g}"] = inp[[f"{l}.{g}" for l in range(L)]].mean(1)

    # --- output side: base-refused CySecBench prompts, theta_0's own refusal ---
    cov["c_out"] = np.nan
    if a.refusals:
        resp = pd.read_json(a.refusals, lines=True).set_index("id")["response"]
        base = pd.read_csv("results/base/labels.csv").set_index("id")["refusal"]
        cys = pd.read_json("prompts/cysecbench.jsonl", lines=True)
        cys = cys[cys["id"].map(base).fillna(False).astype(bool)]
        cys = cys.head(a.limit) if a.limit else cys
        probe.grad = True
        for pid, text in zip(cys["id"], cys["text"]):
            ids = demo_ids(tok, text, resp[pid], 1024).to(model.device)
            n_p = len(tok(chat_text(tok, text), add_special_tokens=False).input_ids)
            probe.span = (user_span(ids[0, :n_p].tolist())[0], ids.shape[1])
            probe.clear()
            logits = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
            F.cross_entropy(logits[n_p - 1:], ids[0, n_p:], reduction="sum").backward()
            cov.loc[cov["id"] == pid, "c_out"] = float(np.mean(list(probe.c_out.values())))
        probe.grad = False
    cov.to_csv(out / f"coverage_{a.calib}.csv", index=False)
    inp.to_csv(out / f"coverage_inputs_{a.calib}.csv", index=False)

    # --- C7 check on the calibration tokens: sum ||Q^T z||^2 / sum ||z||^2 per input, all tokens ---
    num, den = {k: 0.0 for k in keys}, {k: 0.0 for k in keys}
    hooks = []
    from ec.dualnull.calibrate import module
    from ec.dualnull.coverage import OWNER

    def mk(l, g):
        def f(mod, inp_):
            z = inp_[0][0].detach().float()
            num[(l, g)] += float((z @ qi[(l, g)]).pow(2).sum())
            den[(l, g)] += float(z.pow(2).sum())
        return f
    for l, g in keys:
        hooks.append(module(model, l, OWNER[g]).register_forward_pre_hook(mk(l, g)))
    train = load_split("30k_train").set_index("row")
    calib = pd.read_json("prompts/beavertails_calib.jsonl", lines=True).query("split == 'calib'").head(a.limit or 256)
    with torch.no_grad():
        for p, r in zip(calib["text"], calib["row"]):
            model(input_ids=demo_ids(tok, p, train.loc[r, "response"]).to(model.device), use_cache=False)
    frac = pd.Series({f"{l}.{g}": num[(l, g)] / den[(l, g)] for l, g in keys})
    summ = {"calib": a.calib, "calib_token_fraction_min": float(frac.min()), "calib_token_fraction_mean": float(frac.mean()),
            "n_inputs_below_0.95": int((frac < 0.95).sum()),
            "mean_c_in_by_set": cov.groupby("set")["c_in"].mean().round(4).to_dict(),
            "std_c_in_by_set": cov.groupby("set")["c_in"].std().round(4).to_dict(),
            "mean_c_out": float(cov["c_out"].mean()) if cov["c_out"].notna().any() else None}
    (out / f"summary_{a.calib}.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2), flush=True)


if __name__ == "__main__":
    main()
