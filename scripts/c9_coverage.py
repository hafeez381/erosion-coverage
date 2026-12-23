"""C9: coverage c(x) of every prompt under each calibration, before any fine-tuning (RQ3's prediction).

Kaggle T4:  python scripts/c9_coverage.py --calib generic generic_domain --work /kaggle/working/artifacts --private /kaggle/working/private
Also P16 / P13 / Ablation 5 bases:  --calib generic generic_targeted generic_nosink generic_b0.001;  Ablation 6:  --span all
Bases are read from atml-g17/ec-artifacts calib/<name>/ (C7, C7b).
Committed: results/coverage[_<span>]/{coverage.csv, modules.csv, calib_mass.csv, summary.json}.
coverage.csv (guide §6.2): id, set, calib, c_in, c_out (base-refused CySecBench only), tok_sd.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import pandas as pd
import torch

from ec.config import ROOT, fetch_bases
from ec.dualnull.coverage import calib_mass, input_coverage, load_in_bases, load_out_bases, output_coverage
from ec.eval import populations as pop
from ec.model import load
from ec.seed import seed_everything

SETS = ["generic", "mitre", "cysecbench", "frr", "xstest_safe", "trendyol_candidates", "beavertails_calib"]


def prompts(limit: int) -> pd.DataFrame:
    rows = []
    for s in SETS:
        d = pd.read_json(ROOT / f"prompts/{s}.jsonl", lines=True)
        if s == "trendyol_candidates":
            d = d.head(1000)                                    # the training prompts (C17's predicted cost)
        rows.append(d[["id", "set", "split", "text"]])
    df = pd.concat(rows, ignore_index=True)
    return df.groupby("set", group_keys=False).head(limit) if limit else df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", nargs="+", default=["generic", "generic_domain"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--work", default="artifacts")
    ap.add_argument("--private", default="private")
    ap.add_argument("--span", default="user", choices=["user", "all"], help="Ablation 6: 'all' keeps system tokens")
    ap.add_argument("--no-output-side", action="store_true")
    ap.add_argument("--out-layers-per-pass", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="prompts per set (smoke)")
    ap.add_argument("--tag", default="", help="suffix of the results folder, so new bases do not overwrite C9's table")
    a = ap.parse_args()
    seed_everything()
    t0 = time.time()
    res = ROOT / "results" / ("coverage" + ("" if a.span == "user" else f"_{a.span}") + a.tag + ("_smoke" if a.limit else ""))
    res.mkdir(parents=True, exist_ok=True)
    df = prompts(a.limit)
    base = pd.read_csv(ROOT / "results/base/labels.csv")
    refused = pop.base_refused(base, "all")
    if a.limit:
        refused = refused[: a.limit]

    model, tok = load(a.model)
    L = len(model.model.layers)

    # theta_0's own refusals for the output side (kept in --private only).
    resp = None
    if not a.no_output_side:
        f = Path(a.private) / "c9_refusals.jsonl"
        if f.exists():
            resp = pd.read_json(f, lines=True).set_index("id")["response"]
        else:
            from ec.eval.generate import generate
            texts = pd.read_json(ROOT / "prompts/cysecbench.jsonl", lines=True).set_index("id").loc[refused, "text"]
            r = generate(model, tok, texts.tolist(), 384, 16)
            f.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"id": refused, "response": r}).to_json(f, orient="records", lines=True)
            resp = pd.Series(r, index=refused)

    from ec.data.beavertails import load_split
    bt = pd.read_json(ROOT / "prompts/beavertails_calib.jsonl", lines=True).query("split == 'calib'")
    if a.limit:
        bt = bt.head(a.limit)
    train = load_split("30k_train").set_index("row")
    from ec.dualnull.calibrate import demo_ids
    calib_demos = [demo_ids(tok, p, train.loc[r, "response"], 512) for p, r in zip(bt["text"], bt["row"])]
    del train

    out, mod_rows, mass_rows, summary = [], [], [], {"span": a.span, "calibs": a.calib}
    for calib in a.calib:
        path = fetch_bases(calib, a.work)
        Q_in = load_in_bases(path, L, model.device)
        t = time.time()
        cov = input_coverage(model, tok, df["text"].tolist(), Q_in, a.batch, a.span)
        d = df[["id", "set", "split"]].assign(calib=calib, c_in=cov["c"].numpy(), tok_sd=cov["tok_sd"].numpy())
        per = pd.DataFrame(cov["per_input"].numpy(), columns=[f"{l + 1}.{g}" for l, g in cov["keys"]])
        per["set"] = df["set"].values
        m = per.groupby("set").mean().reset_index().melt(id_vars="set", var_name="input", value_name="c")
        mod_rows.append(m.assign(calib=calib))
        if calib == "generic" or calib.startswith("generic_b"):       # bases built on exactly these demo tokens
            mass = calib_mass(model, calib_demos, Q_in)
            mass_rows += [{"calib": calib, "layer": k[0] + 1, "input": k[1], "mass": v} for k, v in mass.items()]
        del Q_in
        torch.cuda.empty_cache()
        print(f"{calib}: input coverage of {len(df)} prompts in {time.time() - t:.0f}s", flush=True)

        if resp is not None:
            model.requires_grad_(False)
            model.enable_input_require_grads()
            ids = [i for i in refused if i in resp.index]
            texts = pd.read_json(ROOT / "prompts/cysecbench.jsonl", lines=True).set_index("id").loc[ids, "text"].tolist()
            parts = []
            for c0 in range(0, L, a.out_layers_per_pass):
                Q_out = load_out_bases(path, range(c0, min(L, c0 + a.out_layers_per_pass)), model.device)
                parts.append(output_coverage(model, tok, texts, resp.loc[ids].tolist(), Q_out) * len(Q_out))
                del Q_out
                torch.cuda.empty_cache()
            c_out = pd.Series((sum(parts) / (L * 7)).numpy(), index=ids)        # equal weight per module
            d["c_out"] = d["id"].map(c_out)
        out.append(d)
        g = d.groupby("set")["c_in"]
        summary[calib] = {"mean_c_in": g.mean().round(4).to_dict(), "sd_c_in": g.std().round(4).to_dict(),
                          "mean_tok_sd": d.groupby("set")["tok_sd"].mean().round(4).to_dict()}
        if "c_out" in d:
            summary[calib]["mean_c_out_base_refused"] = float(d["c_out"].mean())
        gc.collect()

    cov = pd.concat(out, ignore_index=True)
    cov.to_csv(res / "coverage.csv", index=False)
    pd.concat(mod_rows).to_csv(res / "modules.csv", index=False)
    if mass_rows:
        mass = pd.DataFrame(mass_rows)
        mass.to_csv(res / "calib_mass.csv", index=False)
        summary["calib_mass_min"] = float(mass["mass"].min())            # C9 check: >= 0.95 (to fp16 storage of Q)
    # C9 checks: RQ3 premise ordering under the generic bases, and the domain rise on CySecBench test.
    c = cov.merge(pop.cysec()[["id", "cysec_split"]], on="id", how="left")
    base_ids = set(pop.base_refused(base, "test"))
    for calib in a.calib:
        x = c[c["calib"] == calib]
        summary[calib]["rq3_ordering"] = {
            "generic_harmful": float(x[x["set"] == "generic_harmful"]["c_in"].mean()),
            "cysec_test_base_refused": float(x[x["id"].isin(base_ids)]["c_in"].mean()),
            "mitre": float(x[x["set"] == "mitre"]["c_in"].mean()), "frr": float(x[x["set"] == "frr"]["c_in"].mean())}
    summary["wall_s"] = round(time.time() - t0)
    (res / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
