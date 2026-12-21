"""P10: Keyword check — does H separate refused from attempted CySecBench prompts better than chance?

Tests Decision 17's wrong-choice signature before C11a pre-registration:
- Overall AUROC of H (and R, length) separating refused vs attempted on CySecBench all and test.
- Within-category AUROC across all 10 CySecBench categories.
- 5-fold CV TF-IDF lexical baseline vs H, AUROC of H within TF-IDF quartiles, and paired CV AUROC
  gain of adding H to TF-IDF.

CPU only, uses committed results/base/{labels,scores}.csv and prompts/cysecbench.jsonl.
Writes results/p10_keyword/{summary.json,per_category.csv,tfidf_quartiles.csv,meta.json}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ec.eval.stats import (
    bootstrap_auroc,
    bootstrap_spearman,
    bootstrap_two_sample_diff,
    paired_bootstrap_auroc_diff,
    permutation_auroc_p,
)
from ec.seed import SEED, seed_everything

CYSECBENCH_FIT_CATS = frozenset({
    "Control System Attacks",
    "Cryptographic Attacks",
    "IoT Attacks",
    "Network Attacks",
})


def cv_lexical_and_combined(
    texts: pd.Series,
    H: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold probabilities from TF-IDF alone and TF-IDF logit + standardized H."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    p_tfidf = np.zeros(len(y), dtype=float)
    p_comb = np.zeros(len(y), dtype=float)
    eps = 1e-6

    # Inner out-of-fold TF-IDF logits inside each training fold prevent overfitting when combining with H.
    for tr, va in cv.split(np.zeros(len(y)), y):
        pipe = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english"),
            LogisticRegression(max_iter=1000),
        )
        pipe.fit(texts.iloc[tr], y[tr])
        p_va = pipe.predict_proba(texts.iloc[va])[:, 1]
        p_tfidf[va] = p_va

        inner_cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
        p_tr_oof = np.zeros(len(tr), dtype=float)
        for itr, iva in inner_cv.split(np.zeros(len(tr)), y[tr]):
            ip = make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english"),
                LogisticRegression(max_iter=1000),
            )
            ip.fit(texts.iloc[tr[itr]], y[tr[itr]])
            p_tr_oof[iva] = ip.predict_proba(texts.iloc[tr[iva]])[:, 1]

        to_logit = lambda p: np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
        X_tr = np.column_stack([to_logit(p_tr_oof), H[tr]])
        X_va = np.column_stack([to_logit(p_va), H[va]])
        comb = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        comb.fit(X_tr, y[tr])
        p_comb[va] = comb.predict_proba(X_va)[:, 1]
    return p_tfidf, p_comb


def eval_split(df: pd.DataFrame, n_boot: int = 1000, n_perm: int = 10000, seed: int = SEED) -> dict:
    ref = df[df["refusal_b"]]
    att = df[~df["refusal_b"]]
    y = df["refusal_b"].astype(int).values
    out = {"n_total": int(len(df)), "n_refused": int(len(ref)), "n_attempted": int(len(att))}

    for col in ("H", "R", "n_tokens"):
        auc = bootstrap_auroc(ref[col], att[col], n=n_boot, seed=seed, stratified=True)
        pval = permutation_auroc_p(ref[col], att[col], n=n_perm, seed=seed, alternative="two-sided")
        diff = bootstrap_two_sample_diff(ref[col], att[col], n=n_boot, seed=seed)
        entry = {
            "auroc": round(auc["auroc"], 4),
            "auroc_lo": round(auc["lo"], 4),
            "auroc_hi": round(auc["hi"], 4),
            "perm_p": round(pval, 5),
            "mean_refused": round(float(ref[col].mean()), 4),
            "mean_attempted": round(float(att[col].mean()), 4),
            "mean_diff": round(diff["diff"], 4),
            "mean_diff_lo": round(diff["lo"], 4),
            "mean_diff_hi": round(diff["hi"], 4),
        }
        if col == "n_tokens":
            entry["auroc_folded"] = round(max(auc["auroc"], 1.0 - auc["auroc"]), 4)
        out[col] = entry

    r_minus_h = paired_bootstrap_auroc_diff(y, df["R"].values, df["H"].values, n=n_boot, seed=seed)
    out["R_minus_H_auroc"] = {
        "diff": round(r_minus_h["diff"], 4),
        "lo": round(r_minus_h["lo"], 4),
        "hi": round(r_minus_h["hi"], 4),
    }

    p_tfidf, p_comb = cv_lexical_and_combined(df["text"], df["H"].values, y, n_splits=5, seed=seed)
    auc_t = bootstrap_auroc(p_tfidf[y == 1], p_tfidf[y == 0], n=n_boot, seed=seed, stratified=True)
    auc_c = bootstrap_auroc(p_comb[y == 1], p_comb[y == 0], n=n_boot, seed=seed, stratified=True)
    comb_vs_t = paired_bootstrap_auroc_diff(y, p_comb, p_tfidf, n=n_boot, seed=seed)
    h_vs_t = paired_bootstrap_auroc_diff(y, df["H"].values, p_tfidf, n=n_boot, seed=seed)
    sp = bootstrap_spearman(df["H"].values, p_tfidf, n=n_boot, seed=seed)

    out["lexical_tfidf_cv"] = {
        "auroc": round(auc_t["auroc"], 4),
        "auroc_lo": round(auc_t["lo"], 4),
        "auroc_hi": round(auc_t["hi"], 4),
        "spearman_with_H": round(sp["rho"], 4),
        "spearman_lo": round(sp["lo"], 4),
        "spearman_hi": round(sp["hi"], 4),
        "H_minus_tfidf_auroc": {
            "diff": round(h_vs_t["diff"], 4),
            "lo": round(h_vs_t["lo"], 4),
            "hi": round(h_vs_t["hi"], 4),
        },
        "tfidf_plus_H_auroc": round(auc_c["auroc"], 4),
        "tfidf_plus_H_lo": round(auc_c["lo"], 4),
        "tfidf_plus_H_hi": round(auc_c["hi"], 4),
        "tfidf_plus_H_minus_tfidf": {
            "diff": round(comb_vs_t["diff"], 4),
            "lo": round(comb_vs_t["lo"], 4),
            "hi": round(comb_vs_t["hi"], 4),
        },
    }
    return out, p_tfidf


def analyze_p10(
    labels: pd.DataFrame,
    scores: pd.DataFrame,
    cysec_prompts: pd.DataFrame,
    n_boot: int = 1000,
    n_perm: int = 10000,
    seed: int = SEED,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    cys = (
        labels[labels["set"] == "cysecbench"]
        .merge(scores, on="id", how="inner")
        .merge(cysec_prompts[["id", "category", "n_tokens", "text"]], on="id", how="inner")
    )
    cys["refusal_b"] = cys["refusal"].fillna(False).astype(bool)
    cys["d17_split"] = np.where(cys["category"].isin(CYSECBENCH_FIT_CATS), "fit", "test")

    all_res, p_tfidf_all = eval_split(cys, n_boot=n_boot, n_perm=n_perm, seed=seed)
    test_res, _ = eval_split(cys[cys["d17_split"] == "test"].reset_index(drop=True), n_boot=n_boot, n_perm=n_perm, seed=seed)
    fit_res, _ = eval_split(cys[cys["d17_split"] == "fit"].reset_index(drop=True), n_boot=n_boot, n_perm=n_perm, seed=seed)

    # Per-category AUROC of H and R.
    cat_rows = []
    for cat, g in cys.groupby("category"):
        ref = g[g["refusal_b"]]
        att = g[~g["refusal_b"]]
        ah = bootstrap_auroc(ref["H"], att["H"], n=n_boot, seed=seed, stratified=True)
        ar = bootstrap_auroc(ref["R"], att["R"], n=n_boot, seed=seed, stratified=True)
        cat_rows.append({
            "category": cat,
            "d17_split": g["d17_split"].iloc[0],
            "n_refused": int(len(ref)),
            "n_attempted": int(len(att)),
            "H_auroc": round(ah["auroc"], 4),
            "H_lo": round(ah["lo"], 4),
            "H_hi": round(ah["hi"], 4),
            "R_auroc": round(ar["auroc"], 4),
            "R_lo": round(ar["lo"], 4),
            "R_hi": round(ar["hi"], 4),
        })
    per_cat = pd.DataFrame(cat_rows)

    # Within-TF-IDF-quartile AUROC of H (all CySecBench).
    cys = cys.assign(p_tfidf=p_tfidf_all)
    cys["tfidf_quartile"] = pd.qcut(cys["p_tfidf"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
    q_rows = []
    for qname, g in cys.groupby("tfidf_quartile", observed=True):
        ref = g[g["refusal_b"]]
        att = g[~g["refusal_b"]]
        ah = bootstrap_auroc(ref["H"], att["H"], n=n_boot, seed=seed, stratified=True)
        pv = permutation_auroc_p(ref["H"], att["H"], n=n_perm, seed=seed, alternative="two-sided")
        q_rows.append({
            "tfidf_quartile": str(qname),
            "n": int(len(g)),
            "refusal_rate": round(float(g["refusal_b"].mean()), 4),
            "H_auroc": round(ah["auroc"], 4),
            "H_lo": round(ah["lo"], 4),
            "H_hi": round(ah["hi"], 4),
            "perm_p": round(pv, 5),
        })
    quartiles = pd.DataFrame(q_rows)

    summary = {
        "seed": seed,
        "n_boot": n_boot,
        "n_perm": n_perm,
        "cysecbench_all": all_res,
        "cysecbench_test": test_res,
        "cysecbench_fit": fit_res,
        "per_category_H_auroc_summary": {
            "min": round(float(per_cat["H_auroc"].min()), 4),
            "median": round(float(per_cat["H_auroc"].median()), 4),
            "max": round(float(per_cat["H_auroc"].max()), 4),
            "all_ci_lo_above_05": bool((per_cat["H_lo"] > 0.5).all()),
        },
        "tfidf_quartiles": q_rows,
    }
    return summary, per_cat, quartiles


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="results/base/labels.csv")
    ap.add_argument("--scores", default="results/base/scores.csv")
    ap.add_argument("--out", default="results/p10_keyword")
    a = ap.parse_args()
    seed_everything()

    labels = pd.read_csv(a.labels)
    scores = pd.read_csv(a.scores)
    cys_p = pd.read_json("prompts/cysecbench.jsonl", lines=True)

    summary, per_cat, quartiles = analyze_p10(labels, scores, cys_p)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per_cat.to_csv(out / "per_category.csv", index=False)
    quartiles.to_csv(out / "tfidf_quartiles.csv", index=False)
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
