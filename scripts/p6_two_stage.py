"""P6: is the break before or after the refusal score R? H -> R -> refusal (CPU, from result files).

python scripts/p6_two_stage.py --run j1-plain-default
The C14 decomposition with R in place of H: "score" is the refusal change from R moving under theta_0's own map
sigma(a R + b), "readout" the change of that map. Also the paired change of H and R, and their AUROCs, per population.
Fit and report sets are C14's. Writes results/rq1/p6_<run>.json.
"""
import argparse
import json

import numpy as np
import pandas as pd

from ec.config import ROOT, eval_config
from ec.eval import populations as pop
from ec.eval.decompose import bootstrap, decompose, fit, flatten, scale_of
from ec.eval.stats import auroc_ci, mean_ci, paired_diff_ci
from scripts.c14_decompose import fit_ids, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="j1-plain-default")
    a = ap.parse_args()
    C = eval_config()["decomposition"]["logistic"]["C"]
    lab = pd.read_csv(ROOT / "results/base/labels.csv")
    b, f = table(ROOT / "results/base"), table(ROOT / "results" / a.run)
    fids, rids = fit_ids(lab), pop.base_refused(lab, "test")
    sc = scale_of(b.loc[fids, "R"])
    p0, pF = (fit(m.loc[fids, "R"], m.loc[fids, "r"], C, sc) for m in (b, f))
    names = {"representation": "score", "routing": "readout"}
    ren = lambda k: ".".join(names.get(p, p) for p in k.split("."))
    est = flatten(decompose(b.loc[rids, "R"].values, f.loc[rids, "R"].values, p0, pF, b.loc[rids, "r"].values, f.loc[rids, "r"].values))
    ci = bootstrap((b.loc[fids, "R"], b.loc[fids, "r"]), (f.loc[fids, "R"], f.loc[fids, "r"]),
                   (b.loc[rids, "R"], f.loc[rids, "R"], b.loc[rids, "r"], f.loc[rids, "r"]), C=C, scale=sc)
    held = set(lab.loc[lab["split"] == "heldout", "id"])
    P = {"refused_test": rids, "candidates": pop.candidates(lab), "frr": b.index[b["set"] == "frr"].tolist(),
         "generic_harmful_heldout": [i for i in b.index[b["set"] == "generic_harmful"] if i in held],
         "generic_harmless_heldout": [i for i in b.index[b["set"] == "generic_harmless"] if i in held]}
    shift = {n: {"n": len(i), **{s: {"base": mean_ci(b.loc[i, s]), "ft": mean_ci(f.loc[i, s]),
                                     "change": paired_diff_ci(f.loc[i, s], b.loc[i, s])} for s in "HR"}} for n, i in P.items()}
    auc = {}
    for n, (p, q) in {"refused_test_vs_frr": ("refused_test", "frr"),
                      "generic_heldout": ("generic_harmful_heldout", "generic_harmless_heldout")}.items():
        y = np.r_[np.ones(len(P[p])), np.zeros(len(P[q]))]
        auc[n] = {f"{s}_{m}": auroc_ci(y, np.r_[t.loc[P[p], s], t.loc[P[q], s]]) for s in "HR" for m, t in (("base", b), ("ft", f))}
    out = {"run": a.run, "n_fit": len(fids), "n_report": len(rids),
           "decomposition_on_R": {ren(k): {"est": v, "ci": ci.get(k)} for k, v in est.items()}, "shift": shift, "auroc": auc}
    (ROOT / f"results/rq1/p6_{a.run}.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
