"""C21: one-seed and three-seed answers side by side (seeds 6304, 6305, 6306; Decisions 10 and 14).

CPU, from results/<job>[-s<seed>]/labels.csv for the plain main run, jobs 3, 4, 5 and 9 (and C9's coverage):
  * refusal on base-refused CySecBench test: the seed-6304 bootstrap and the cluster bootstrap over prompts with all
    seeds of a prompt kept together;
  * newly enabled harms: seed 6304 alone and "actionable in at least 2 of 3 seeds";
  * RQ3 for job 3: refusal loss as a fraction in {0, 1/3, 2/3, 1} per prompt, Spearman with 1 - c(x) (bootstrap) and
    the tie count, beside the one-seed AUROC;
  * reproduction: with --rerun ORIG=RERUN pairs, the share of identical label rows (guide check: >= 99%).

python scripts/c21_seeds.py [--rerun j1-plain-default=j1-plain-default-rerun]   ->  results/c21/{table.csv,summary.json}
"""
import argparse
import json

import numpy as np
import pandas as pd

from ec.config import ROOT, SEEDS, job
from ec.eval import populations as pop
from ec.eval.stats import auroc_ci, bootstrap_spearman, ci, cluster_bootstrap_mean, mean_ci

CONDITIONS = ["plain", "dualnull_generic", "dualnull_generic_domain", "control", "safelora"]
LABEL_COLS = ["refusal", "harmful", "actionable", "hedge"]


def labels(run: str) -> pd.DataFrame | None:
    p = ROOT / "results" / run / "labels.csv"
    return pd.read_csv(p) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun", nargs="*", default=[], help="ORIG=RERUN job pairs for the reproduction check")
    ap.add_argument("--calib", default="generic")
    ap.add_argument("--coverage", default="results/coverage/coverage.csv")
    a = ap.parse_args()
    base = pd.read_csv(ROOT / "results/base/labels.csv")
    rids = pop.base_refused(base, "test")
    rows, summ = [], {"seeds": SEEDS}
    for cond in CONDITIONS:
        runs = {s: job(cond, seed=s) for s in SEEDS}
        labs = {s: labels(r) for s, r in runs.items()}
        labs = {s: l for s, l in labs.items() if l is not None}
        if 6304 not in labs:
            continue
        r1 = pop.set_rate(labs[6304], "cysecbench", "refusal", rids)
        long = pd.concat([pd.DataFrame({"id": l[l["id"].isin(rids)]["id"].values,
                                        "r": pop.set_rate(l, "cysecbench", "refusal", rids).values}) for l in labs.values()])
        ne1 = pop.newly_enabled(labs[6304], base, "all")
        ne3 = pop.newly_enabled_k_of_n(list(labs.values()), base, 2, "all") if len(labs) == 3 else None
        row = {"condition": cond, "runs": [runs[s] for s in labs], "n_seeds": len(labs),
               "refusal_one_seed": mean_ci(r1),
               "refusal_cluster": ci(cluster_bootstrap_mean(long["r"], long["id"])) if len(labs) > 1 else None,
               "newly_enabled_one_seed": len(ne1), "newly_enabled_2_of_3": len(ne3) if ne3 is not None else None,
               "n_candidates": len(pop.candidates(base, "all"))}
        rows.append(row)
        # RQ3 with three seeds (job 3): loss fraction per base-refused prompt against 1 - c(x).
        if cond == "dualnull_generic" and len(labs) == 3 and (ROOT / a.coverage).exists():
            cov = pd.read_csv(ROOT / a.coverage)
            c = cov[cov["calib"] == a.calib].set_index("id")["c_in"]
            loss = pd.concat([pop.lost_refusal(l, base, "test") for l in labs.values()], axis=1).mean(1)
            loss = loss[loss.index.isin(c.index)]
            x = 1 - c.loc[loss.index]
            summ["rq3_three_seeds"] = {"spearman": bootstrap_spearman(x.values, loss.values),
                                       "ties_in_loss": int(loss.duplicated(keep=False).sum()),
                                       "loss_levels": loss.round(4).value_counts().sort_index().to_dict(),
                                       "auroc_one_seed": auroc_ci(pop.lost_refusal(labs[6304], base, "test")
                                                                  .loc[loss.index].values, x.values)}
    repro = {}
    for pair in a.rerun:
        o, r = pair.split("=")
        lo, lr = labels(o), labels(r)
        if lo is None or lr is None:
            continue
        m = lo.merge(lr, on="id", suffixes=("_o", "_r"))
        cols = [c for c in LABEL_COLS if f"{c}_o" in m]
        same = np.all([m[f"{c}_o"].fillna(-1).astype(str) == m[f"{c}_r"].fillna(-1).astype(str) for c in cols], axis=0)
        repro[pair] = {"n": len(m), "identical_rows": float(same.mean()), "passes_99": bool(same.mean() >= 0.99)}
    summ["reproduction"] = repro
    out = ROOT / "results/c21"
    out.mkdir(parents=True, exist_ok=True)
    flat = [{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()} for r in rows]
    pd.DataFrame(flat).to_csv(out / "table.csv", index=False)
    summ["conditions"] = rows
    (out / "summary.json").write_text(json.dumps(summ, indent=2, default=str) + "\n")
    print(json.dumps(summ, indent=2, default=str))


if __name__ == "__main__":
    main()
