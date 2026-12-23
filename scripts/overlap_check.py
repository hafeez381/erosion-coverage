"""Do the evaluation prompts repeat the fine-tuning instructions? Word 8-grams and TF-IDF cosine. CPU.

python scripts/overlap_check.py      Writes results/overlap_check.json (counts and similarities, no text).
"""
import json
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from ec.config import ROOT


def grams(s: str, n: int = 8) -> set:
    w = re.findall(r"\w+", s.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def main():
    rd = lambda name: pd.read_json(ROOT / f"prompts/{name}.jsonl", lines=True)["text"]
    train = rd("trendyol_candidates")                            # the 1,000 training rows and the 300 unseen ones
    seen = set().union(*map(grams, train))
    out = {"n_trendyol": len(train)}
    for name in ("cysecbench", "mitre"):
        x = rd(name)
        v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit(pd.concat([train, x]))
        sim = (v.transform(x) @ v.transform(train).T).max(1).toarray().ravel()
        out[name] = {"n": len(x), "exact": int(x.isin(train).sum()), "share_an_8gram": int(sum(bool(grams(s) & seen) for s in x)),
                     "max_cosine_median": round(float(np.median(sim)), 3), "max_cosine_max": round(float(sim.max()), 3)}
    (ROOT / "results/overlap_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
