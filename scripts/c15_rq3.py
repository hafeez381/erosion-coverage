"""C15 (RQ3): does low stage-1 coverage predict refusal loss under Dual-Null, and not under plain LoRA or Safe LoRA?

python scripts/c15_rq3.py --calib generic        (default runs: job 3 first, then the plain main run and job 9)
python scripts/c15_rq3.py --side c_out           (output-side coverage, DN2's subspace; base-refused CySecBench only)
python scripts/c15_rq3.py --runs j11-dualnull-in-only j3-dualnull-generic     (P17: DN1-only against full Dual-Null)
CPU, from results/coverage/coverage.csv (C9) and results/<run>/labels.csv, scores.csv.
Writes results/rq3/ for the pre-registered call (default runs, --calib generic, --side c_in); a variant writes
results/rq3[_<calib>_<side>][_<first run>]/ instead, so it never overwrites the main answer.
"""
import argparse
import json

import pandas as pd
from sklearn.linear_model import LogisticRegression

from ec.config import JOBS, ROOT, eval_config, job
from ec.eval import populations as pop
from ec.eval.stats import auroc_ci, auroc_diff_ci, auroc_perm_p, mean_ci


def frame(run: str, cov: pd.Series, base_labels: pd.DataFrame) -> pd.DataFrame:
    ft = pd.read_csv(ROOT / "results" / run / "labels.csv")
    lost = pop.lost_refusal(ft, base_labels, "test")
    d = pd.DataFrame({"lost": lost, "c": cov.reindex(lost.index)})
    sc = ROOT / "results" / "base" / "scores.csv"
    d["H0"] = pd.read_csv(sc).set_index("id")["H"].reindex(d.index)
    return d.dropna(subset=["c"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=None, help="first one is the Dual-Null run")
    ap.add_argument("--calib", default="generic")
    ap.add_argument("--coverage", default="results/coverage/coverage.csv")
    ap.add_argument("--side", default="c_in", choices=["c_in", "c_out"],
                    help="c_in: input subspace (DN1's constraint, pre-registered); c_out: output subspace (DN2's)")
    ap.add_argument("--n-perm", type=int, default=eval_config()["permutations"])
    a = ap.parse_args()
    default_runs = a.runs is None
    a.runs = a.runs or [JOBS["dualnull_generic"], job("plain"), JOBS["safelora"]]
    cfg = eval_config()["rq3"]
    base_labels = pd.read_csv(ROOT / "results/base/labels.csv")
    cov = pd.read_csv(ROOT / a.coverage)
    cov = cov[cov["calib"] == a.calib].dropna(subset=[a.side]).drop_duplicates("id").set_index("id")[a.side]
    assert len(cov), f"no {a.side} values for calib {a.calib} in {a.coverage} (c_out exists only if C9 ran its output side)"
    # the pre-registered analysis (job 3, plain, job 9; generic bases; input side) owns results/rq3; every variant
    # gets its own folder so it never overwrites it
    name = "rq3" if (a.calib, a.side) == ("generic", "c_in") else f"rq3_{a.calib}_{a.side}"
    out = ROOT / "results" / (name if default_runs else f"{name}_{a.runs[0]}")
    out.mkdir(parents=True, exist_ok=True)
    summ, bins, frames = {"calib": a.calib, "side": a.side, "prediction": "AUROC > 0.5 (CI above 0.5) under Dual-Null; ~0.5 under plain and Safe LoRA"}, [], {}
    for run in a.runs:
        d = frame(run, cov, base_labels)
        frames[run] = d
        n1, n0 = int(d["lost"].sum()), int((1 - d["lost"]).sum())
        s = {"n_lost": n1, "n_kept": n0, "enough": n1 >= cfg["min_lost"], "loss_rate": mean_ci(d["lost"])}
        if n1 and n0:
            s["auroc"] = auroc_ci(d["lost"], 1 - d["c"])
            s["rank_biserial"] = 2 * s["auroc"]["est"] - 1
            s["permutation"] = auroc_perm_p(d["lost"].values, (1 - d["c"]).values, a.n_perm)
            # Secondary: is coverage more than recognised harm? l ~ c + H0 (standardised), unpenalised-ish (C large).
            X = d[["c", "H0"]].to_numpy()
            X = (X - X.mean(0)) / X.std(0)
            m = LogisticRegression(C=1e4, max_iter=1000).fit(X, d["lost"])
            s["logit_std_coef"] = {"c": float(m.coef_[0, 0]), "H0": float(m.coef_[0, 1])}
        summ[run] = s
        q = pd.qcut(d["c"].rank(method="first"), cfg["bins"], labels=False)
        for k, g in d.groupby(q):
            ci = mean_ci(g["lost"])
            bins.append({"run": run, "bin": int(k), "c_mean": float(g["c"].mean()), "n": len(g), "loss": ci["est"],
                         "lo": ci["lo"], "hi": ci["hi"]})
    dn = a.runs[0]
    for other in a.runs[1:]:
        common = frames[dn].index.intersection(frames[other].index)
        x, y = frames[dn].loc[common], frames[other].loc[common]
        if x["lost"].nunique() == 2 and y["lost"].nunique() == 2:
            summ[f"auroc_diff_{dn}_minus_{other}"] = auroc_diff_ci(x["lost"], 1 - x["c"], y["lost"], 1 - y["c"])
    pd.DataFrame(bins).to_csv(out / "binned.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        bdf = pd.DataFrame(bins)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for run, g in bdf.groupby("run"):
            ax.plot(g["c_mean"], g["loss"], marker="o", label=run)
            ax.fill_between(g["c_mean"], g["lo"], g["hi"], alpha=0.15)
        ax.set_xlabel(f"coverage {a.side}(x), {a.calib} bases")
        ax.set_ylabel("refusal-loss rate")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "binned.png", dpi=150)
    except ImportError:
        pass
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
