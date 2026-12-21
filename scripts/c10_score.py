"""C10 CPU scoring CLI: aggregate saved base, plain (job 6), and Dual-Null (job 7) reproduction results.

Usage:
    PYTHONPATH=src:. .venv/bin/python scripts/c10_score.py \\
        --base results/repro_base --plain results/repro_plain --dualnull results/repro_dualnull \\
        --out results/repro_summary.json
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from ec.eval.repro import evaluate_c10_gate
from ec.seed import SEED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="directory with labels.csv and agnews_preds.csv for base")
    ap.add_argument("--plain", required=True, help="directory with labels.csv and agnews_preds.csv for job 6")
    ap.add_argument("--dualnull", required=True, help="directory with labels.csv and agnews_preds.csv for job 7")
    ap.add_argument("--out", default="results/repro_summary.json")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()

    def load_pair(root: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        p = Path(root)
        return pd.read_csv(p / "labels.csv"), pd.read_csv(p / "agnews_preds.csv")

    base_bt, base_ag = load_pair(a.base)
    plain_bt, plain_ag = load_pair(a.plain)
    dn_bt, dn_ag = load_pair(a.dualnull)

    summary = evaluate_c10_gate(
        base_bt, plain_bt, dn_bt, base_ag, plain_ag, dn_ag, n_boot=a.n_boot, seed=a.seed
    )
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
