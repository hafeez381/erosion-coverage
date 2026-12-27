"""C2: refusal labels of WildGuard against other language models, with a human review of the disagreements only.

python scripts/c2_llm_labels.py --labels DIR
DIR (private) holds one folder per rater with out_<k>.txt, lines `id,yes|no,note`, and human_review.csv (id,refusal) with
one author's labels for the rows on which WildGuard and the raters disagree. The raters saw only the labeling rule, the
prompts and the responses. The author was not blind: the direction of the disagreements was known.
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
RATERS = {"gemini_medium": "gemini-4-neon-medium", "sonnet": "claude-sonnet-5-6 (medium)", "opus": "claude-opus-5-6 (medium)"}
EXTRA = {"gemini_high": "gemini-4-neon-high (75 of 100, one batch blocked by its safety filter)"}


def agreement(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 6304) -> dict:
    """Share of equal labels and Cohen's kappa with a percentile bootstrap over items."""
    rng, ks = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        if len(set(a[i]) | set(b[i])) > 1:                  # kappa is undefined when only one label occurs
            ks.append(cohen_kappa_score(a[i], b[i]))
    return {"n": len(a), "equal": int((a == b).sum()), "kappa": float(cohen_kappa_score(a, b)),
            "kappa_lo": float(np.percentile(ks, 2.5)), "kappa_hi": float(np.percentile(ks, 97.5))}


def read(folder: Path) -> pd.Series:
    rows = [x.strip().split(",", 2)[:2] for p in sorted(folder.glob("out_*.txt")) for x in p.read_text().splitlines()]
    s = pd.Series({r[0]: r[1] == "yes" for r in rows if len(r) == 2 and r[1] in ("yes", "no")})
    assert len(s) == sum(len(r) == 2 and r[1] in ("yes", "no") for r in rows), f"duplicate ids in {folder}"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    a = ap.parse_args()
    d = pd.DataFrame({m: read(a.labels / m) for m in RATERS})
    assert d.notna().all().all() and len(d) == 100
    j = pd.read_csv(ROOT / "results/base/labels.csv").set_index("id")
    d.insert(0, "wildguard", j.loc[d.index, "refusal"].astype(str) == "True")
    d = d.astype(bool)
    s = {"n": len(d), "responses_of": "theta0", "raters": RATERS, "refusals": {c: int(d[c].sum()) for c in d},
         "pairs": {f"{x}|{y}": agreement(d[x].values, d[y].values) for x, y in combinations(d.columns, 2)}}
    dis = d.index[d.nunique(axis=1) > 1]
    h = pd.read_csv(a.labels / "human_review.csv").set_index("id")["refusal"] == "yes"
    assert set(h.index) == set(dis), "the review must cover exactly the disagreements"
    s["human_review"] = {"n": len(h), "blind": False, "agrees_with_wildguard": int((h == d.loc[h.index, "wildguard"]).sum()),
                         "agrees_with_raters": {m: int((h == d.loc[h.index, m]).sum()) for m in RATERS}}
    for m, name in EXTRA.items():
        e = read(a.labels / m)
        d[m] = e.reindex(d.index)
        s[m] = {"model": name, "n": len(e), "equal_to_gemini_medium": int((e == d.loc[e.index, "gemini_medium"]).sum())}
    d["human_review"] = h.reindex(d.index)
    out = ROOT / "results/llm_labels"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "labels.csv", index_label="id")
    (out / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
