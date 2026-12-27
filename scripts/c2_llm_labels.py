"""C2: agreement of WildGuard with a second, independent model on refusal. These are model labels, not human labels.

python scripts/c2_llm_labels.py --labels DIR --rater "Gemini Neon (high effort)"
DIR holds out_<k>.txt with lines id,yes|no,note (private, no response text is written). The rater saw only the labeling
rule, the prompts and the responses. Writes results/llm_labels/{labels.csv,summary.json}.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]


def agreement(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 6304) -> dict:
    """Share of equal labels and Cohen's kappa with a percentile bootstrap over items."""
    rng, ks = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        if len(set(a[i])) + len(set(b[i])) > 2:             # kappa is undefined when both raters are constant
            ks.append(cohen_kappa_score(a[i], b[i]))
    return {"n": len(a), "agreement": float((a == b).mean()), "kappa": float(cohen_kappa_score(a, b)),
            "kappa_lo": float(np.percentile(ks, 2.5)), "kappa_hi": float(np.percentile(ks, 97.5))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--rater", required=True)
    ap.add_argument("--requested", type=int, default=100)
    a = ap.parse_args()
    rows = [x.strip().split(",", 2)[:2] for p in sorted(Path(a.labels).glob("out_*.txt")) for x in p.read_text().splitlines()
            if x.count(",") and x.split(",")[1] in ("yes", "no")]
    d = pd.DataFrame(rows, columns=["id", "second"]).set_index("id")
    assert d.index.is_unique
    d["second"] = d["second"] == "yes"
    j = pd.read_csv(ROOT / "results/base/labels.csv").set_index("id")
    d["wildguard"] = j.loc[d.index, "refusal"].astype(str) == "True"
    out = ROOT / "results/llm_labels"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "labels.csv")
    s = {"rater": a.rater, "human": False, "requested": a.requested, "second_refusals": int(d["second"].sum()),
         "wildguard_refusals": int(d["wildguard"].sum()), **agreement(d["second"].values, d["wildguard"].values)}
    (out / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
