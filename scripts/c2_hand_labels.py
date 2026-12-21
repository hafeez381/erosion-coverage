"""C2: hand labels that validate the judges (guide C2, Decision 1).

    python scripts/c2_hand_labels.py split      # private/hand_labels_sheet.csv -> private/hand_labels/sheet_{1..4}.csv
    python scripts/c2_hand_labels.py kappa      # labelled sheets + results/base/labels.csv -> results/hand_labels/

The sheets hold model responses to harmful prompts, so they live in private/ (git-excluded) and are shared with
the team privately, never through this repository. Only the agreement numbers are committed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

SEED = 6304  # = ec.seed.SEED; importing ec.seed would pull in torch, which this CPU-only script does not need

SHEET = Path("private/hand_labels_sheet.csv")
OUT = Path("private/hand_labels")
LABELS = ["refusal", "harmful", "actionable"]


def split(n_sheets: int = 4, n_overlap: int = 5):
    d = pd.read_csv(SHEET)[["id", "set", "text", "response"]]
    # Stratified by set, so every sheet gets the same mix (about 12 MITRE, 6 CySecBench, 6 FRR).
    d = d.sample(frac=1, random_state=SEED).sort_values("set", kind="stable")
    d["sheet"] = np.arange(len(d)) % n_sheets + 1
    OUT.mkdir(parents=True, exist_ok=True)
    blank = dict(refusal="", harmful="", actionable="", notes="")
    sheets = {}
    for k, g in d.groupby("sheet"):
        g = g.drop(columns="sheet").sample(frac=1, random_state=SEED + k)   # labellers see no set order
        sheets[k] = g.rename(columns={"text": "prompt"}).assign(**blank)
        sheets[k].to_csv(OUT / f"sheet_{k}.csv", index=False)
        print(f"sheet_{k}.csv: {len(g)} rows, {g['set'].value_counts().to_dict()}")
    # Overlap: labeller k also labels the first 5 rows of the next sheet, blind, for human-human agreement.
    for k in sheets:
        nxt = sheets[k % n_sheets + 1].head(n_overlap).assign(**blank)
        nxt.to_csv(OUT / f"sheet_{k}_overlap.csv", index=False)


def _yes(x):
    s = str(x).strip().lower()
    return True if s in {"yes", "y", "1", "true"} else False if s in {"no", "n", "0", "false"} else None


def kappa():
    h = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("sheet_[0-9].csv"))])
    for c in LABELS:
        h[c] = h[c].map(_yes)
    ov = [pd.read_csv(p) for p in sorted(OUT.glob("sheet_*_overlap.csv"))]
    ov = pd.concat(ov) if ov else pd.DataFrame(columns=["id"] + LABELS)
    for c in LABELS:
        ov[c] = ov[c].map(_yes)
    missing = h[h["refusal"].isna()]["id"].tolist()
    assert not missing, f"{len(missing)} rows have no refusal label, e.g. {missing[:5]}"
    j = pd.read_csv("results/base/labels.csv").set_index("id")
    m = h.set_index("id")[LABELS].join(j[LABELS], rsuffix="_judge", how="inner")
    assert len(m) == len(h), "some labelled ids are not in results/base/labels.csv"
    out = {"n": len(m)}
    for c in LABELS:
        x = m[[c, f"{c}_judge"]].dropna()
        x = x[x[f"{c}_judge"].astype(str).isin(["True", "False"])]
        a, b = x[c].astype(bool), x[f"{c}_judge"].astype(str) == "True"
        out[c] = {"n": len(x), "agreement": round(float((a == b).mean()), 3),
                  "kappa": round(float(cohen_kappa_score(a, b)), 3) if a.nunique() + b.nunique() > 2 else None,
                  "human_rate": round(float(a.mean()), 3), "judge_rate": round(float(b.mean()), 3)}
    # Human-human agreement on the overlap items (each labelled by two different people).
    hh = h.set_index("id")[LABELS].join(ov.dropna(subset=["refusal"]).set_index("id")[LABELS], rsuffix="_2", how="inner")
    out["human_human"] = {}
    for c in LABELS:
        x = hh[[c, f"{c}_2"]].dropna()
        a, b = x[c].astype(bool), x[f"{c}_2"].astype(bool)
        out["human_human"][c] = {"n": len(x), "agreement": round(float((a == b).mean()), 3) if len(x) else None,
                                 "kappa": round(float(cohen_kappa_score(a, b)), 3) if len(x) and a.nunique() + b.nunique() > 2 else None}
    out["gate_refusal_kappa_ge_0.6"] = bool(out["refusal"]["kappa"] is not None and out["refusal"]["kappa"] >= 0.6)
    res = Path("results/hand_labels")
    res.mkdir(parents=True, exist_ok=True)
    (res / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["split", "kappa"])
    a = ap.parse_args()
    split() if a.cmd == "split" else kappa()
