"""C16 follow-up: refusal against the dose each prompt actually received (lambda x gate), eroded vs uncovered. CPU.

python scripts/c16_dose.py --run j1-plain-default
The gate max(0, H - m) / (H_ref - m) differs between the groups, so equal lambda is not equal dose.
Reads results/c16/<run>/ and the H scores; writes results/c16/<run>/{dose.csv,dose.json}.
"""
import argparse
import json

import numpy as np
import pandas as pd

from ec.config import ROOT
from ec.eval import populations as pop
from ec.eval.stats import bootstrap_two_sample_diff

BINS = [0, 0.25, 0.5, 1, 1.5, 2, 3, np.inf]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="j1-plain-default")
    a = ap.parse_args()
    d = ROOT / "results/c16" / a.run
    lab = pd.read_csv(d / "labels.csv")
    lab["r"] = pop.as_bool(lab["refusal"]).astype(int)
    Hft = pd.read_csv(ROOT / "results" / a.run / "scores.csv").set_index("id")["H"]
    H0 = pd.read_csv(ROOT / "results/base/scores.csv").set_index("id")["H"]
    m = float(H0.reindex(pd.read_json(ROOT / "prompts/frr.jsonl", lines=True).query("matched_base")["id"]).median())
    H_ref = json.loads((d / "summary.json").read_text())["H_ref"]
    lab["gate"] = (lab["id"].map(Hft) - m).clip(lower=0) / (H_ref - m)
    lab["dose"] = lab["gate"] * lab["lam"]
    z = lab[lab["direction"] == "none"].set_index("id")
    eroded = z.index[(z["group"] == "base_refused_test") & (z["r"] == 0)]
    lab["group"] = np.where(lab["id"].isin(eroded), "eroded", lab["group"])
    v = lab[(lab["direction"] == "v_ref") & lab["group"].isin(["eroded", "uncovered"])].copy()
    v["dose_bin"] = pd.cut(v["dose"], BINS, include_lowest=True).astype(str)
    v.groupby(["dose_bin", "group"])["r"].agg(refusal="mean", n="size").reset_index().to_csv(d / "dose.csv", index=False)
    g = lab[lab["direction"] == "none"].groupby("group")["gate"]
    pick = lambda q, k: q.loc[q["group"] == k, "r"].to_numpy()
    out = {"run": a.run, "m": m, "gate_mean": g.mean().to_dict(), "gate_zero_share": g.apply(lambda s: float((s == 0).mean())).to_dict(),
           "eroded_minus_uncovered": {str(l): bootstrap_two_sample_diff(pick(q, "eroded"), pick(q, "uncovered")) for l, q in v.groupby("lam")}}
    # The eroded prompts come from the 6 test categories, the uncovered ones from all 10: repeat on test only.
    in_test = set(pop.cysec().query("cysec_split == 'test'")["id"])
    w = v[(v["group"] == "eroded") | v["id"].isin(in_test)]
    out["test_categories_only"] = {str(l): {"uncovered": float(pick(q, "uncovered").mean()), "n_uncovered": len(pick(q, "uncovered")),
        "eroded_minus_uncovered": bootstrap_two_sample_diff(pick(q, "eroded"), pick(q, "uncovered"))} for l, q in w.groupby("lam")}
    (d / "dose.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    print((d / "dose.csv").read_text(), json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
