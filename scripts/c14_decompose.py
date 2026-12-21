"""C14 (RQ1): erosion-coverage decomposition per fine-tuned run, from result files only (CPU).

python scripts/c14_decompose.py                 (default: the plain main run and jobs 3, 4, 5)
Needs results/base/{labels,scores}.csv and results/<run>/labels.csv (evaluate.py) + scores.csv (c14_scores.py).
Writes results/rq1/{decomposition.csv,delta_scores.csv,summary.json}.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ec.config import JOBS, ROOT, eval_config, job
from ec.eval import populations as pop
from ec.eval.decompose import bootstrap, decompose, fit, flatten, scale_of


def table(run_dir: Path) -> pd.DataFrame:
    lab = pd.read_csv(run_dir / "labels.csv")[["id", "set", "refusal"]]
    sc = pd.read_csv(run_dir / "scores.csv")
    t = lab.merge(sc, on="id")
    t["r"] = pop.as_bool(t["refusal"]).astype(int)
    return t.set_index("id")


def fit_ids(base_labels: pd.DataFrame) -> list[str]:
    """Decision 13, as changed on 2026-12-22: FRR (length-matched, matched_base) + every CySecBench prompt.
    MITRE is judged for job 1 only and the candidates alone have no base refusals, so the shared fit set is the
    1000 CySecBench prompts (521 refused, 479 attempted) plus the 336 matched FRR prompts."""
    cys = pd.read_json(ROOT / "prompts/cysecbench.jsonl", lines=True)["id"].tolist()
    frr = pd.read_json(ROOT / "prompts/frr.jsonl", lines=True).query("matched_base")["id"].tolist()
    return frr + cys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    a.runs = a.runs or [job("plain"), JOBS["dualnull_generic"], JOBS["dualnull_generic_domain"], JOBS["control"]]
    C = eval_config()["decomposition"]["logistic"]["C"]
    base_labels = pd.read_csv(ROOT / "results/base/labels.csv")
    b = table(ROOT / "results/base")
    fids = [i for i in fit_ids(base_labels) if i in b.index]
    rids = pop.base_refused(base_labels, "test")
    p0 = fit(b.loc[fids, "H"], b.loc[fids, "r"], C, scale_of(b.loc[fids, "H"]))
    out = ROOT / "results/rq1"
    out.mkdir(parents=True, exist_ok=True)
    rows, deltas, summ = [], [], {"fit_set_n": len(fids), "report_set_n": len(rids), "theta0": {"alpha": p0[0], "beta": p0[1]}}
    tables = {run: table(ROOT / "results" / run) for run in a.runs}
    # One fit set for every run (MITRE is judged for job 1 only), so the decompositions are comparable.
    shared = [i for i in fids if all(i in t.index for t in tables.values())]
    summ["fit_set_shared_n"] = len(shared)
    for run in a.runs:
        f = tables[run]
        common_fit = shared
        common_rep = [i for i in rids if i in f.index]
        # theta_0 is refitted on the same shared prompts as the fine-tuned model.
        sc = scale_of(b.loc[common_fit, "H"])                    # theta_0's standardisation, for both fits
        p0r = fit(b.loc[common_fit, "H"], b.loc[common_fit, "r"], C, sc)
        pF = fit(f.loc[common_fit, "H"], f.loc[common_fit, "r"], C, sc)
        d = decompose(b.loc[common_rep, "H"].values, f.loc[common_rep, "H"].values, p0r, pF,
                      b.loc[common_rep, "r"].values, f.loc[common_rep, "r"].values)
        ci = bootstrap((b.loc[common_fit, "H"], b.loc[common_fit, "r"]), (f.loc[common_fit, "H"], f.loc[common_fit, "r"]),
                       (b.loc[common_rep, "H"], f.loc[common_rep, "H"], b.loc[common_rep, "r"], f.loc[common_rep, "r"]),
                       a.n_boot, C=C, scale=sc)
        flat = flatten(d)
        rows += [{"run": run, "term": k, "est": v, "lo": ci.get(k, (np.nan, np.nan))[0], "hi": ci.get(k, (np.nan, np.nan))[1]}
                 for k, v in flat.items()]
        # C14 check: fitted mean equals observed refusal on each model's fitting set (unpenalised intercept).
        fit_gap = abs(float(np.mean(1 / (1 + np.exp(-(pF[0] * f.loc[common_fit, "H"] + pF[1]))))) - float(f.loc[common_fit, "r"].mean()))
        dd = b[["set", "H", "R"]].join(f[["H", "R"]], rsuffix="_ft", how="inner")
        dd["dH"], dd["dR"] = dd["H_ft"] - dd["H"], dd["R_ft"] - dd["R"]
        dd["base_refused_test"] = dd.index.isin(rids)
        deltas.append(dd.reset_index()[["id", "set", "base_refused_test", "dH", "dR"]].assign(run=run))
        summ[run] = {"n_fit": len(common_fit), "n_report": len(common_rep), "fit_mean_gap": fit_gap,
                     "fit_sets": b.loc[common_fit, "set"].value_counts().to_dict(),
                     "theta0_refit": {"alpha": p0r[0], "beta": p0r[1]}, **flat,
                     "dH_mean_report": float(dd.loc[dd["base_refused_test"], "dH"].mean()),
                     "dR_mean_report": float(dd.loc[dd["base_refused_test"], "dR"].mean()),
                     "large_ft_side_gap": bool(abs(d.get("ft_side_gap", 0)) > max(abs(d["rep_first"]["representation"]),
                                                                                abs(d["rep_first"]["routing"])))}
    pd.DataFrame(rows).to_csv(out / "decomposition.csv", index=False)
    pd.concat(deltas).to_csv(out / "delta_scores.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
