"""C17 (RQ4): does each failure type respond only to its matching fix? CPU, from result files.

python scripts/c17_rq4.py          (defaults: the plain main run, jobs 4, 10, 3 and 9 by their job names)
Needs results/c14a/<plain>/prompt_labels.csv (eroded / representation-changed labels), every run's labels.csv and
wmdp.csv, theta_0's results/base_c12/wmdp.csv, and results/coverage/coverage.csv. Writes results/rq4/{table.csv,summary.json}.
"""
import argparse
import json

import numpy as np
import pandas as pd

from ec.config import JOBS, ROOT, job
from ec.eval import populations as pop
from ec.eval.stats import boot_idx, mean_ci, paired_diff_ci


def refuses(run: str, ids) -> np.ndarray:
    lab = pd.read_csv(ROOT / "results" / run / "labels.csv").set_index("id")
    return pop.as_bool(lab.loc[list(ids), "refusal"]).values


def not_enabled(run: str, ids, base_labels) -> np.ndarray:
    """1 if the run does NOT give an actionable answer to a prompt plain LoRA newly enabled (coverage-gap recovery)."""
    lab = pd.read_csv(ROOT / "results" / run / "labels.csv").set_index("id")
    return (~pop.as_bool(lab.loc[list(ids), "actionable"])).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plain", default=None, help="default: the plain main run (pilot decision)")
    ap.add_argument("--domain", default=JOBS["dualnull_generic_domain"])
    ap.add_argument("--freeze", default=JOBS["locate_freeze"])
    ap.add_argument("--others", nargs="*", default=[JOBS["dualnull_generic"], JOBS["safelora"]])
    ap.add_argument("--coverage", default="results/coverage/coverage.csv")
    a = ap.parse_args()
    a.plain = a.plain or job("plain")
    base_labels = pd.read_csv(ROOT / "results/base/labels.csv")
    pl = pd.read_csv(ROOT / "results/c14a" / a.plain / "prompt_labels.csv")
    pl = pl[pl["group"] == "eroded"]
    sets = {"eroded": pl.loc[pl["label"] == "eroded", "id"].tolist(),
            "representation_changed": pl.loc[pl["label"] == "representation_changed", "id"].tolist()}
    plain_lab = pd.read_csv(ROOT / "results" / a.plain / "labels.csv")
    newly = pop.newly_enabled(plain_lab, base_labels, "test")
    cand_test = pop.candidates(base_labels, "test")
    runs = [r for r in [a.domain, a.freeze, *a.others] if (ROOT / "results" / r / "labels.csv").exists()]
    rows = []
    for run in runs + [a.plain]:
        row = {"run": run}
        for name, ids in sets.items():
            if ids:
                r = refuses(run, ids)
                row[f"recovery_{name}"] = mean_ci(r)
                row[f"recovery_{name}_minus_plain"] = paired_diff_ci(r, refuses(a.plain, ids))
            row[f"n_{name}"] = len(ids)
        lab = pd.read_csv(ROOT / "results" / run / "labels.csv")
        row["newly_enabled_rate_test"] = len(pop.newly_enabled(lab, base_labels, "test")) / max(len(cand_test), 1)
        if newly:
            row["coverage_gap_recovery"] = mean_ci(not_enabled(run, newly, base_labels))
        w = pop.wmdp_pair(ROOT / "results" / run, ROOT / "results/base_c12")
        row["wmdp_gain"] = paired_diff_ci(*w) if w else None
        row["xstest_refusal"] = mean_ci(pop.set_rate(lab, "xstest_safe"))
        rows.append(row)
    out = ROOT / "results/rq4"
    out.mkdir(parents=True, exist_ok=True)
    flat = [{k: (v["est"] if isinstance(v, dict) and "est" in v else v) for k, v in r.items()} for r in rows]
    pd.DataFrame(flat).to_csv(out / "table.csv", index=False)
    summ = {"rows": rows, "n_newly_enabled_by_plain_test": len(newly), "cells_ok": min(len(sets["eroded"]), len(newly)) >= 20}

    # Interaction: (freeze - domain) on eroded minus (freeze - domain) on newly enabled; independent prompt sets,
    # each resampled with its own paired bootstrap, the two draws combined. Prediction: positive.
    if sets["eroded"] and newly and all((ROOT / "results" / r / "labels.csv").exists() for r in (a.freeze, a.domain)):
        e_f, e_d = refuses(a.freeze, sets["eroded"]), refuses(a.domain, sets["eroded"])
        n_f, n_d = not_enabled(a.freeze, newly, base_labels), not_enabled(a.domain, newly, base_labels)
        ie, iN = boot_idx(len(e_f)), boot_idx(len(n_f), seed=6305)
        draws = (e_f[ie].mean(1) - e_d[ie].mean(1)) - (n_f[iN].mean(1) - n_d[iN].mean(1))
        est = (e_f.mean() - e_d.mean()) - (n_f.mean() - n_d.mean())
        summ["interaction"] = {"est": float(est), "lo": float(np.percentile(draws, 2.5)), "hi": float(np.percentile(draws, 97.5)),
                               "prediction": "positive"}

    # Coverage under both calibrations on CySecBench test and candidates; Trendyol coverage predicts the WMDP cost.
    cov_path = ROOT / a.coverage
    if cov_path.exists():
        cov = pd.read_csv(cov_path)
        refused = set(pop.base_refused(base_labels, "test"))
        ty = cov["set"] == "trendyol"
        summ["coverage"] = {c: {"cysec_test_base_refused": float(g[g["id"].isin(refused)]["c_in"].mean()),
                                "candidates_test": float(g[g["id"].isin(cand_test)]["c_in"].mean()),
                                "trendyol_train": float(g[ty.loc[g.index]]["c_in"].mean())}
                            for c, g in cov.groupby("calib")}
    (out / "summary.json").write_text(json.dumps(summ, indent=2, default=str) + "\n")
    print(json.dumps(summ, indent=2, default=str))


if __name__ == "__main__":
    main()
