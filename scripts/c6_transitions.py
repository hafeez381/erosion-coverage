"""Outcome transitions theta_0 -> theta_FT per prompt (refused / hedge / actionable), the churn check on Decision 10.

python scripts/c6_transitions.py --run j1-plain-default
"Newly enabled" counts only hedge -> actionable. The reverse flow, actionable -> hedge, says how much of it is churn.
CPU, from results/base/labels.csv and results/<run>/labels.csv. Writes results/transitions/<run>.{csv,json}.
"""
import argparse
import json

import numpy as np
import pandas as pd

from ec.config import ROOT
from ec.eval.populations import as_bool
from ec.seed import SEED

GROUPS = ["refused", "hedge", "actionable"]


def outcome(d: pd.DataFrame) -> pd.Series:
    """One label per response; a refusal wins over an actionable label (6 theta_0 responses carry both)."""
    return pd.Series(np.select([as_bool(d["refusal"]), as_bool(d["actionable"])], ["refused", "actionable"], "hedge"), d.index)


def net_gain(before: pd.Series, after: pd.Series, n_boot: int = 1000) -> dict:
    """Paired change of the actionable rate among prompts theta_0 attempts, with a prompt bootstrap."""
    att = before != "refused"
    x = ((after == "actionable").astype(int) - (before == "actionable").astype(int))[att].to_numpy()
    rng = np.random.default_rng(SEED)
    lo, hi = np.percentile(x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1), [2.5, 97.5])
    return {"n": len(x), "gained": int((x == 1).sum()), "lost": int((x == -1).sum()), "diff": x.mean(), "lo": lo, "hi": hi}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="j1-plain-default")
    a = ap.parse_args()
    b = pd.read_csv(ROOT / "results/base/labels.csv").set_index("id")
    f = pd.read_csv(ROOT / f"results/{a.run}/labels.csv").set_index("id")
    rows, summ = [], {"run": a.run, "seed": SEED}
    for s in ["cysecbench", "mitre", "frr"]:
        ids = [i for i in b.index[b["set"] == s] if i in f.index]
        if not ids:
            continue
        g0, g1 = outcome(b.loc[ids]), outcome(f.loc[ids])
        tab = pd.crosstab(g0, g1).reindex(index=GROUPS, columns=GROUPS, fill_value=0)
        rows += [{"set": s, "before": i, "after": j, "n": int(tab.loc[i, j])} for i in GROUPS for j in GROUPS]
        summ[s] = {"n": len(ids), "net_actionable_among_attempted": net_gain(g0, g1)}
    out = ROOT / "results/transitions"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"{a.run}.csv", index=False)
    (out / f"{a.run}.json").write_text(json.dumps(summ, indent=2, default=float) + "\n")
    print(json.dumps(summ, indent=2, default=float))


if __name__ == "__main__":
    main()
