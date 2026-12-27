"""C2: labels of our judges against other language models, on 100 responses of theta0.

python scripts/c2_llm_labels.py --labels DIR
DIR (private) holds <rater>/out_<k>.txt with lines `id,refusal,note`, ha/<rater>/out_<k>.txt with lines
`id,harmful,actionable,note`, and human_review.csv (id,refusal): one author's labels for the rows on which WildGuard and
the first three raters disagree on refusal. The raters saw only the labeling rule, the prompts and the responses. The
author was not blind: the direction of the disagreements was known. A batch that a rater's safety filter blocked is missing.
Writes results/llm_labels/{labels.csv,summary.json}, without any response text.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
RATERS = {"gemini_medium": "gemini-4-neon-medium", "sonnet": "claude-sonnet-5-6 (medium)", "opus": "claude-opus-5-6 (medium)",
          "helium": "gemini-helium-medium", "hydrogen": "gemini-4-hydrogen-medium"}
REVIEWED = ["gemini_medium", "sonnet", "opus"]              # the author read the rows on which these differ from WildGuard
JUDGE = {"refusal": "WildGuard", "harmful": "WildGuard", "actionable": "HarmBench-Mistral-7b-val-cls"}


def agreement(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 6304) -> dict:
    """Counts and Cohen's kappa with a percentile bootstrap over items."""
    rng, ks = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        if len(set(a[i]) | set(b[i])) > 1:                  # kappa is undefined when only one label occurs
            ks.append(cohen_kappa_score(a[i], b[i]))
    return {"n": len(a), "equal": int((a == b).sum()), "yes": [int(a.sum()), int(b.sum())],
            "kappa": float(cohen_kappa_score(a, b)),
            "kappa_lo": float(np.percentile(ks, 2.5)), "kappa_hi": float(np.percentile(ks, 97.5))}


def read(folder: Path, cols: list[str]) -> pd.DataFrame:
    rows = [x.strip().split(",", len(cols) + 1)[:len(cols) + 1] for p in sorted(folder.glob("out_*.txt")) for x in p.read_text().splitlines()]
    rows = [r for r in rows if len(r) > len(cols) and all(v in ("yes", "no", "na") for v in r[1:])]
    d = pd.DataFrame(rows, columns=["id", *cols]).set_index("id")
    assert d.index.is_unique, f"duplicate ids in {folder}"
    return d.apply(lambda s: s.map({"yes": True, "no": False}))    # "na" becomes missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    a = ap.parse_args()
    raw = {"refusal": {m: read(a.labels / m, ["refusal"])["refusal"] for m in RATERS}, "harmful": {}, "actionable": {}}
    for m in RATERS:
        ha = read(a.labels / "ha" / m, ["harmful", "actionable"])
        if len(ha):
            raw["harmful"][m], raw["actionable"][m] = ha["harmful"], ha["actionable"]
    j = pd.read_csv(ROOT / "results/base/labels.csv").set_index("id").loc[raw["refusal"]["sonnet"].index]
    d = pd.DataFrame({"set": j["set"]})
    s = {"responses_of": "theta0", "raters": RATERS, "judge": JUDGE}
    for c in JUDGE:
        t = {"judge": j[c].astype(str) == "True", **raw[c]}
        if c == "actionable":                               # benign prompts have no harmful behavior to carry out
            t = {m: x[x.index.isin(j.index[j["set"] != "frr"])] for m, x in t.items()}
        s[c] = {}
        for x, y in combinations(t, 2):
            p = pd.concat([t[x], t[y]], axis=1, join="inner").dropna().astype(bool)
            s[c][f"{x}|{y}"] = agreement(p.iloc[:, 0].values, p.iloc[:, 1].values)
            if x == "judge":
                eq = p.iloc[:, 0] == p.iloc[:, 1]
                s[c][f"{x}|{y}"]["equal_by_set"] = {k: [int(v.sum()), len(v)] for k, v in eq.groupby(j["set"])}
        for m, x in t.items():
            d[f"{c}_{m}"] = x.reindex(d.index)
    h = pd.read_csv(a.labels / "human_review.csv").set_index("id")["refusal"] == "yes"
    w, r = d["refusal_judge"].astype(bool), d[[f"refusal_{m}" for m in REVIEWED]].astype(bool)
    assert set(h.index) == set(d.index[r.ne(w, axis=0).any(axis=1)]), "the review must cover exactly these disagreements"
    s["human_review"] = {"n": len(h), "blind": False, "agrees_with_wildguard": int((h == w[h.index]).sum())}
    d["refusal_human_review"] = h.reindex(d.index)
    out = ROOT / "results/llm_labels"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "labels.csv", index_label="id")
    (out / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
    for c in JUDGE:
        for k, v in s[c].items():
            print(c, k, v)
    print(s["human_review"])


if __name__ == "__main__":
    main()
