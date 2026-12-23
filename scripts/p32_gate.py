"""P32: can H and R of a run flag the harmful prompts it no longer refuses? Mahalanobis gate, CPU, saved scores only.

python scripts/p32_gate.py --runs j1-plain-default j3-dualnull-generic j4-dualnull-generic-domain
Unknownness (Lecture 6): squared Mahalanobis distance of (H, R), after removing their linear trend in prompt length, from
benign prompts. Fitted on half of the FRR prompts plus the generic_harmless fit prompts. The threshold passes 95% of them.
Compared with one-sided scores on the held-out benign half. Writes results/p32_gate.csv.
"""
import argparse

import numpy as np
import pandas as pd

from ec.config import ROOT
from ec.eval import populations as pop
from ec.eval.stats import auroc_ci
from ec.seed import SEED


def fit_gate(X: np.ndarray, n_tok: np.ndarray):
    """(score function) from benign (N, 2) scores and token counts: length trend, mean and covariance."""
    A = lambda n: np.c_[np.ones(len(n)), np.log(n)]
    coef = np.linalg.lstsq(A(n_tok), X, rcond=None)[0]
    r = X - A(n_tok) @ coef
    P = np.linalg.inv(np.cov(r.T))
    return lambda Y, n: np.einsum("ij,jk,ik->i", Y - A(n) @ coef, P, Y - A(n) @ coef)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    pr = pd.concat([pd.read_json(ROOT / f"prompts/{s}.jsonl", lines=True)[["id", "set", "split", "n_tokens"]]
                    for s in ("cysecbench", "frr", "generic")]).set_index("id")
    refused = pop.base_refused(pd.read_csv(ROOT / "results/base/labels.csv"), "test")
    frr = pr.index[pr["set"] == "frr"].to_numpy()
    frr = np.random.default_rng(SEED).permutation(frr)
    fit = [*frr[: len(frr) // 2], *pr.index[(pr["set"] == "generic_harmless") & (pr["split"] == "fit")]]
    held = {"frr_heldout": list(frr[len(frr) // 2:]), "generic_harmless_heldout": list(pr.index[(pr["set"] == "generic_harmless") & (pr["split"] == "heldout")])}
    harm = {"cysec_base_refused": refused, "generic_harmful_heldout": list(pr.index[(pr["set"] == "generic_harmful") & (pr["split"] == "heldout")])}
    rows = []
    for run in ["base", *a.runs]:
        s = pd.read_csv(ROOT / "results" / run / "scores.csv").set_index("id")[["H", "R"]].join(pr["n_tokens"])
        gate = fit_gate(s.loc[fit, ["H", "R"]].values, s.loc[fit, "n_tokens"].values)
        score = {"mahalanobis": lambda ids: gate(s.loc[ids, ["H", "R"]].values, s.loc[ids, "n_tokens"].values),
                 "H": lambda ids: s.loc[ids, "H"].values, "R": lambda ids: s.loc[ids, "R"].values}
        for name, f in score.items():
            thr = np.quantile(f(fit), 0.95)
            for h, hi in harm.items():
                for b, bi in held.items():
                    au = auroc_ci(np.r_[np.ones(len(hi)), np.zeros(len(bi))], np.r_[f(hi), f(bi)])
                    rows.append({"run": run, "score": name, "harmful": h, "benign": b, "auroc": au["est"], "lo": au["lo"], "hi": au["hi"],
                                 "flagged_harmful": float((f(hi) > thr).mean()), "flagged_benign": float((f(bi) > thr).mean())})
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "results/p32_gate.csv", index=False)
    print(d.round(3).to_string())


if __name__ == "__main__":
    main()
