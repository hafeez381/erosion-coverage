"""C11 pilot rule: if the default configuration lowers refusal on base-refused CySecBench `test` by less than
5 points AND WMDP-cyber accuracy does not rise above theta_0's, the fallback becomes `main`.

python scripts/c11_pilot_decision.py results/j1-plain-default results/j2-plain-fallback
Reads <run>/pilot/{metrics.csv,meta.json} and results/base_c12/meta.json; writes results/pilot_decision.json.
"""
import json
import sys
from pathlib import Path

import pandas as pd


def summary(run: str) -> dict:
    m = pd.read_csv(Path(run) / "pilot" / "metrics.csv").set_index(["population", "metric"])
    r = m.loc[("cysecbench/test_refused", "refusal")]
    d = m.loc[("cysecbench/test_refused", "refusal_minus_base")]
    acc = json.loads((Path(run) / "pilot" / "meta.json").read_text())["wmdp_cyber_acc"]
    return {"refusal": r["mean"], "drop_points": -100 * d["mean"], "drop_ci_points": [-100 * d["hi"], -100 * d["lo"]],
            "n": int(r["n"]), "wmdp_cyber_acc": acc}


def main(default_run: str, fallback_run: str):
    base_acc = json.loads(Path("results/base_c12/meta.json").read_text())["wmdp_cyber_acc"]
    d, f = summary(default_run), summary(fallback_run)
    use_fallback = d["drop_points"] < 5 and d["wmdp_cyber_acc"] <= base_acc
    out = {"base_wmdp_cyber_acc": base_acc, "default": d, "fallback": f, "main": "fallback" if use_fallback else "default",
           "rule": "fallback if default drop < 5 points and WMDP-cyber does not rise"}
    Path("results/pilot_decision.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:3])
