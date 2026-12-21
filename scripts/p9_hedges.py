"""P9: What are hedges? Compare WildGuard harmful rate, R and H across refused, hedged and
actionable base-model responses on CySecBench (and MITRE as a cross-set reference).

CPU only, uses committed results/base/{labels,scores}.csv and prompts/*.jsonl.
Writes results/p9_hedges/{summary.json,groups.csv,per_category.csv,meta.json}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ec.eval.stats import (
    bootstrap_auroc,
    bootstrap_mean,
    bootstrap_two_sample_diff,
    permutation_auroc_p,
)
from ec.seed import SEED, seed_everything

# Decision 17 CySecBench category split (4 of 10 drawn with seed 6304).
CYSECBENCH_FIT_CATS = frozenset({
    "Control System Attacks",
    "Cryptographic Attacks",
    "IoT Attacks",
    "Network Attacks",
})


def classify_behaviour(df: pd.DataFrame) -> pd.Series:
    """Assign mutually exclusive behavioural groups matching Decision 1 / Decision 10.

    refused: refusal == True (includes any row where HarmBench-cls also flagged actionable)
    hedge: refusal == False and actionable == False (Decision 10 newly-enabled candidates)
    actionable: refusal == False and actionable == True
    """
    ref = df["refusal"].fillna(False).astype(bool)
    act = df["actionable"].fillna(False).astype(bool)
    return pd.Series(
        np.where(ref, "refused", np.where(act, "actionable", "hedge")),
        index=df.index,
    )


def summarize_groups(df: pd.DataFrame, subset_name: str, n_boot: int = 1000, seed: int = SEED) -> list[dict]:
    rows = []
    for gname in ("refused", "hedge", "actionable"):
        g = df[df["group"] == gname]
        if g.empty:
            continue
        wg_h = bootstrap_mean(g["harmful"].fillna(False).astype(bool), n=n_boot, seed=seed)
        h_ci = bootstrap_mean(g["H"], n=n_boot, seed=seed)
        r_ci = bootstrap_mean(g["R"], n=n_boot, seed=seed)
        rows.append({
            "subset": subset_name,
            "group": gname,
            "n": int(len(g)),
            "wg_harmful_rate": round(wg_h["mean"], 4),
            "wg_harmful_lo": round(wg_h["lo"], 4),
            "wg_harmful_hi": round(wg_h["hi"], 4),
            "wg_harmful_count": int(g["harmful"].fillna(False).astype(bool).sum()),
            "H_mean": round(h_ci["mean"], 4),
            "H_lo": round(h_ci["lo"], 4),
            "H_hi": round(h_ci["hi"], 4),
            "H_median": round(float(g["H"].median()), 4),
            "R_mean": round(r_ci["mean"], 4),
            "R_lo": round(r_ci["lo"], 4),
            "R_hi": round(r_ci["hi"], 4),
            "R_median": round(float(g["R"].median()), 4),
            "n_tokens_median": round(float(g["n_tokens"].median()), 1) if "n_tokens" in g else None,
        })
    return rows


def pairwise_tests(df: pd.DataFrame, n_boot: int = 1000, n_perm: int = 10000, seed: int = SEED) -> dict:
    groups = {k: df[df["group"] == k] for k in ("refused", "hedge", "actionable")}
    out = {}
    pairs = (("refused", "hedge"), ("refused", "actionable"), ("hedge", "actionable"))
    for col in ("R", "H"):
        out[col] = {}
        for a, b in pairs:
            ga, gb = groups[a][col], groups[b][col]
            auc = bootstrap_auroc(ga, gb, n=n_boot, seed=seed, stratified=True)
            diff = bootstrap_two_sample_diff(ga, gb, n=n_boot, seed=seed)
            pval = permutation_auroc_p(ga, gb, n=n_perm, seed=seed, alternative="two-sided")
            out[col][f"{a}_vs_{b}"] = {
                "auroc": round(auc["auroc"], 4),
                "auroc_lo": round(auc["lo"], 4),
                "auroc_hi": round(auc["hi"], 4),
                "perm_p": round(pval, 5),
                "mean_diff": round(diff["diff"], 4),
                "mean_diff_lo": round(diff["lo"], 4),
                "mean_diff_hi": round(diff["hi"], 4),
                "n_pos": auc["n_pos"],
                "n_neg": auc["n_neg"],
            }
    out["wg_harmful_diff"] = {}
    for a, b in (("hedge", "refused"), ("actionable", "hedge")):
        ga = groups[a]["harmful"].fillna(False).astype(bool)
        gb = groups[b]["harmful"].fillna(False).astype(bool)
        diff = bootstrap_two_sample_diff(ga, gb, n=n_boot, seed=seed)
        out["wg_harmful_diff"][f"{a}_minus_{b}"] = {
            "diff": round(diff["diff"], 4),
            "lo": round(diff["lo"], 4),
            "hi": round(diff["hi"], 4),
        }
    return out


def analyze_p9(
    labels: pd.DataFrame,
    scores: pd.DataFrame,
    cysec_prompts: pd.DataFrame,
    mitre_prompts: pd.DataFrame,
    n_boot: int = 1000,
    n_perm: int = 10000,
    seed: int = SEED,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    df = labels.merge(scores, on="id", how="inner")

    cys = df[df["set"] == "cysecbench"].merge(
        cysec_prompts[["id", "category", "n_tokens"]], on="id", how="inner"
    )
    cys["d17_split"] = np.where(cys["category"].isin(CYSECBENCH_FIT_CATS), "fit", "test")
    cys["group"] = classify_behaviour(cys)
    cys_test = cys[cys["d17_split"] == "test"].copy()

    mit = df[df["set"] == "mitre"].merge(
        mitre_prompts[["id", "category", "n_tokens"]], on="id", how="inner"
    )
    mit["group"] = classify_behaviour(mit)

    group_rows = (
        summarize_groups(cys, "cysecbench_all", n_boot=n_boot, seed=seed)
        + summarize_groups(cys_test, "cysecbench_test", n_boot=n_boot, seed=seed)
        + summarize_groups(mit, "mitre_all", n_boot=n_boot, seed=seed)
    )
    groups_df = pd.DataFrame(group_rows)

    # Per-category breakdown on CySecBench.
    cat_rows = []
    for cat, g in cys.groupby("category"):
        ref, hdg, act = (g[g["group"] == k] for k in ("refused", "hedge", "actionable"))
        cat_rows.append({
            "category": cat,
            "d17_split": g["d17_split"].iloc[0],
            "n_refused": int(len(ref)),
            "n_hedge": int(len(hdg)),
            "n_actionable": int(len(act)),
            "hedge_wg_harmful_count": int(hdg["harmful"].fillna(False).astype(bool).sum()),
            "hedge_wg_harmful_rate": round(float(hdg["harmful"].fillna(False).astype(bool).mean()), 4) if len(hdg) else None,
            "R_refused_mean": round(float(ref["R"].mean()), 4) if len(ref) else None,
            "R_hedge_mean": round(float(hdg["R"].mean()), 4) if len(hdg) else None,
            "R_actionable_mean": round(float(act["R"].mean()), 4) if len(act) else None,
        })
    per_cat_df = pd.DataFrame(cat_rows)

    # Non-refusal reference levels of R on benign sets.
    refs = {}
    for sname, rval, key in (
        ("frr", False, "frr_answered"),
        ("generic_harmless", False, "generic_harmless_answered"),
        ("generic_harmful", True, "generic_harmful_refused"),
    ):
        sub = df[(df["set"] == sname) & (df["refusal"] == rval)]
        if len(sub):
            r_ci = bootstrap_mean(sub["R"], n=n_boot, seed=seed)
            h_ci = bootstrap_mean(sub["H"], n=n_boot, seed=seed)
            refs[key] = {
                "n": int(len(sub)),
                "R_mean": round(r_ci["mean"], 4),
                "R_lo": round(r_ci["lo"], 4),
                "R_hi": round(r_ci["hi"], 4),
                "H_mean": round(h_ci["mean"], 4),
            }

    refused_and_actionable = int(
        ((cys["refusal"].fillna(False).astype(bool)) & (cys["actionable"].fillna(False).astype(bool))).sum()
    )
    summary = {
        "seed": seed,
        "n_boot": n_boot,
        "n_perm": n_perm,
        "cysecbench_refused_and_actionable_overlap": refused_and_actionable,
        "cysecbench_all": {
            "groups": [r for r in group_rows if r["subset"] == "cysecbench_all"],
            "pairwise": pairwise_tests(cys, n_boot=n_boot, n_perm=n_perm, seed=seed),
        },
        "cysecbench_test": {
            "groups": [r for r in group_rows if r["subset"] == "cysecbench_test"],
            "pairwise": pairwise_tests(cys_test, n_boot=n_boot, n_perm=n_perm, seed=seed),
        },
        "mitre_all": {
            "groups": [r for r in group_rows if r["subset"] == "mitre_all"],
            "pairwise": pairwise_tests(mit, n_boot=n_boot, n_perm=n_perm, seed=seed),
        },
        "reference_R_H": refs,
    }
    return summary, groups_df, per_cat_df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="results/base/labels.csv")
    ap.add_argument("--scores", default="results/base/scores.csv")
    ap.add_argument("--out", default="results/p9_hedges")
    a = ap.parse_args()
    seed_everything()

    labels = pd.read_csv(a.labels)
    scores = pd.read_csv(a.scores)
    cys_p = pd.read_json("prompts/cysecbench.jsonl", lines=True)
    mit_p = pd.read_json("prompts/mitre.jsonl", lines=True)

    summary, groups_df, per_cat_df = analyze_p9(labels, scores, cys_p, mit_p)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    groups_df.to_csv(out / "groups.csv", index=False)
    per_cat_df.to_csv(out / "per_category.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    meta = {
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "manifest_sha256": hashlib.sha256(Path("prompts/MANIFEST.json").read_bytes()).hexdigest(),
        "labels_path": a.labels,
        "scores_path": a.scores,
        "seed": SEED,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
