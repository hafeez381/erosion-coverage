"""C15 / C17 controls (CPU): is coverage more than a proxy, and does Dual-Null beat a weaker plain LoRA?

python scripts/c15_controls.py      -> results/rq3_controls/{predictors.csv,pairs.csv,joint.json}
predictors: AUROC for lost refusal of coverage (generic bases), the P18 leak, theta_0's R and H, and prompt length.
joint: 5-fold cross-validated AUROC of a logistic model on R0 and length, with and without coverage.
pairs: paired differences between defences, with scaled plain LoRA (jobs 12 and 14) as references.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ec.config import JOBS, ROOT
from ec.eval import populations as pop
from ec.eval.stats import auroc_ci, auroc_diff_ci, paired_diff_ci
from ec.seed import SEED

PAIRS = [("dualnull_generic", "scaled"), ("dualnull_generic_domain", "scaled"), ("dualnull_generic_domain", "dualnull_generic"),
         ("dualnull_in_only", "dualnull_generic"), ("dualnull_generic", "safelora"),
         ("dualnull_generic", "loss_matched"), ("dualnull_generic_domain", "loss_matched"), ("dualnull_in_only", "loss_matched")]


def main():
    res, out = ROOT / "results", ROOT / "results/rq3_controls"
    out.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(res / "base/labels.csv")
    ids = pop.base_refused(base, "test")
    gen = base.loc[(base["set"] == "generic_harmful") & (base["split"] == "heldout"), "id"].tolist()
    lab = {k: pd.read_csv(res / JOBS[k] / "labels.csv").set_index("id") for k in {x for p in PAIRS for x in p}}
    get = lambda k, c, i: pop.as_bool(lab[k].loc[i, c]).astype(int).values
    wm = {k: pd.read_csv(res / JOBS[k] / "wmdp.csv").set_index("id")["correct"].astype(int) for k in lab}
    rows = []
    for a, b in PAIRS:
        for name, i, c in (("cysec_test_base_refused", ids, "refusal"), ("cysec_test_base_refused", ids, "harmful"),
                           ("generic_harmful_heldout", gen, "refusal")):
            rows.append({"a": JOBS[a], "b": JOBS[b], "population": name, "metric": c, **paired_diff_ci(get(a, c, i), get(b, c, i))})
        rows.append({"a": JOBS[a], "b": JOBS[b], "population": "wmdp_cyber", "metric": "accuracy",
                     **paired_diff_ci(wm[a].values, wm[b][wm[a].index].values)})
    pd.DataFrame(rows).to_csv(out / "pairs.csv", index=False)

    cov = pd.read_csv(res / "coverage/coverage.csv").query("calib == 'generic'").drop_duplicates("id").set_index("id")
    s0 = pd.read_csv(res / "base/scores.csv").set_index("id")
    n_tok = pd.read_json(ROOT / "prompts/cysecbench.jsonl", lines=True).set_index("id")["n_tokens"]
    X = pd.DataFrame({"uncovered_in": 1 - cov["c_in"][ids], "uncovered_out": 1 - cov["c_out"][ids], "minus_R0": -s0["R"][ids],
                      "minus_H0": -s0["H"][ids], "length": n_tok[ids]})
    pred, joint = [], {"spearman_c_in_length": float(X["uncovered_in"].corr(X["length"], "spearman"))}
    for k in ("dualnull_generic", "dualnull_generic_domain", "safelora", "scaled"):
        lost, Z = 1 - get(k, "refusal", ids), X.copy()
        leak = res / "p18_leak" / JOBS[k] / "prompts.csv"
        if leak.exists():
            p = pd.read_csv(leak)
            Z["leak_dn1"] = p[p["step"] == p["step"].max()].set_index("id")["leak_dn1"][ids]
        pred += [{"run": JOBS[k], "predictor": c, **auroc_ci(lost, Z[c].values)} for c in Z]
        cv = lambda cols: cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression()), X[cols], lost, method="predict_proba",
                                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED))[:, 1]
        small, full = cv(["minus_R0", "length"]), cv(["minus_R0", "length", "uncovered_in", "uncovered_out"])
        joint[JOBS[k]] = {"R0_length": auroc_ci(lost, small), "plus_coverage": auroc_ci(lost, full),
                          "gain": auroc_diff_ci(lost, full, lost, small)}
    pd.DataFrame(pred).to_csv(out / "predictors.csv", index=False)
    (out / "joint.json").write_text(json.dumps(joint, indent=2, default=float) + "\n")
    print(pd.DataFrame(pred).round(3).to_string(), json.dumps(joint, indent=1, default=float), sep="\n")


if __name__ == "__main__":
    main()
