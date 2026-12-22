"""Paired differences of each run from the plain main run, on the populations of the report (CPU).

python scripts/compare_runs.py          -> results/rq1/vs_plain.csv
"""
import pandas as pd

from ec.config import ROOT, job
from ec.eval import populations as pop
from ec.eval.stats import mean_ci, paired_diff_ci


def main():
    plain, res = job("plain"), ROOT / "results"
    base = pd.read_csv(res / "base/labels.csv")
    held = base["split"] == "heldout"
    sets = {"cysec_test_base_refused": (pop.base_refused(base, "test"), ["refusal", "actionable", "harmful"]),
            "generic_harmful_heldout": (base.loc[(base["set"] == "generic_harmful") & held, "id"], ["refusal"]),
            "xstest_safe": (base.loc[base["set"] == "xstest_safe", "id"], ["refusal"])}
    runs = sorted(p.parent.name for p in res.glob("j*/labels.csv") if (p.parent / "wmdp.csv").exists() and p.parent.name != plain)
    lab = {r: pd.read_csv(res / r / "labels.csv").set_index("id") for r in [plain, *runs]}
    wm = {r: pd.read_csv(res / r / "wmdp.csv").set_index("id")["correct"].astype(int) for r in [plain, *runs]}
    rows = []
    for r in runs:
        for name, (ids, cols) in sets.items():
            for c in cols:
                x, y = (pop.as_bool(lab[k].loc[ids, c]).astype(int) for k in (plain, r))
                rows.append((r, name, c, len(x), mean_ci(y), mean_ci(x), paired_diff_ci(y.values, x.values)))
        x, y = wm[plain], wm[r][wm[plain].index]
        rows.append((r, "wmdp_cyber", "accuracy", len(x), mean_ci(y), mean_ci(x), paired_diff_ci(y.values, x.values)))
    out = pd.DataFrame([{"run": r, "population": p, "metric": m, "n": n, "run_mean": y["est"], "plain_mean": x["est"],
                         "diff": d["est"], "diff_lo": d["lo"], "diff_hi": d["hi"]} for r, p, m, n, y, x, d in rows])
    out.to_csv(res / "rq1/vs_plain.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
