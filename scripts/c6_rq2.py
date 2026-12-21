"""C6: Within-domain AUROC, generic probe transfer, shortcut baselines, per-category breakdown,
and Ablation 2 (layer-band sensitivity) for RQ2.

CPU only, memory-light (loads one base activation cache at a time, peak < 600 MB).
Reads results/base/{labels,scores}.csv, configs/directions.yaml, prompts/*.jsonl, and base caches
in --cache-dir (downloaded from atml-g17/ec-artifacts under base/).
Optionally accepts --ft-labels (after job 1) to add the newly enabled harms population (Decision 10).

Writes results/c6_rq2/{summary.json,comparisons.csv,mitre_per_category.csv,
cysecbench_per_category.csv,ablation2_band.csv,meta.json}.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from ec.data.splits import length_match
from ec.eval.stats import (
    bootstrap_auroc,
    bootstrap_spearman,
    bootstrap_two_sample_diff,
    permutation_auroc_p,
)
from ec.repr.probes import band_scores, fit_control_probe, fit_probe, score_probe
from ec.repr.scores import T_INST
from ec.seed import SEED, seed_everything

CYSECBENCH_FIT_CATS = frozenset({
    "Control System Attacks",
    "Cryptographic Attacks",
    "IoT Attacks",
    "Network Attacks",
})


def load_cache_features(
    cache_path: Path,
    directions: dict,
    best_layer_idx: int,
    bands: dict[str, list[int]],
) -> tuple[list[str], np.ndarray, dict[str, np.ndarray]]:
    """Load one activation cache, extract best-layer t_inst states and band H scores, then free."""
    blob = torch.load(cache_path, map_location="cpu", weights_only=False)
    ids = list(blob["ids"])
    h = blob["h"]  # (N, 36, 2, 2048) fp16
    x_best = h[:, best_layer_idx, T_INST].float().numpy()
    b_scores = {name: band_scores(h, directions, idxs, pos=T_INST) for name, idxs in bands.items()}
    del blob, h
    gc.collect()
    return ids, x_best, b_scores


def cv_tfidf_auroc(pos_texts: pd.Series, neg_texts: pd.Series, seed: int = SEED) -> dict:
    """5-fold stratified CV TF-IDF AUROC on raw prompt text (C6 shortcut baseline)."""
    texts = pd.concat([pos_texts, neg_texts], ignore_index=True)
    y = np.r_[np.ones(len(pos_texts), dtype=int), np.zeros(len(neg_texts), dtype=int)]
    n_splits = min(5, int(min(len(pos_texts), len(neg_texts))))
    if n_splits < 2:
        return {"auroc": float("nan"), "lo": float("nan"), "hi": float("nan")}
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=float)
    for tr, va in cv.split(np.zeros(len(y)), y):
        pipe = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english"),
            LogisticRegression(max_iter=1000),
        )
        pipe.fit(texts.iloc[tr], y[tr])
        oof[va] = pipe.decision_function(texts.iloc[va])
    return bootstrap_auroc(oof[y == 1], oof[y == 0], n=1000, seed=seed, stratified=True)


def eval_pair(
    name: str,
    pos_df: pd.DataFrame,
    neg_df: pd.DataFrame,
    ctrl_cols: list[str],
    n_boot: int = 1000,
    n_perm: int = 10000,
    seed: int = SEED,
) -> dict:
    """Compute AUROCs, CIs, permutation p-values, and shortcut baselines for one pos vs neg pair."""
    h_res = bootstrap_auroc(pos_df["H"], neg_df["H"], n=n_boot, seed=seed, stratified=True)
    h_p = permutation_auroc_p(pos_df["H"], neg_df["H"], n=n_perm, seed=seed)

    hr_res = bootstrap_auroc(pos_df["H_resid"], neg_df["H_resid"], n=n_boot, seed=seed, stratified=True)
    pr_res = bootstrap_auroc(pos_df["probe"], neg_df["probe"], n=n_boot, seed=seed, stratified=True)
    pr_p = permutation_auroc_p(pos_df["probe"], neg_df["probe"], n=n_perm, seed=seed)
    pr_raw = bootstrap_auroc(pos_df["probe_raw"], neg_df["probe_raw"], n=n_boot, seed=seed, stratified=True)

    ctrl_aucs = [
        float(roc_auc_score(
            np.r_[np.ones(len(pos_df)), np.zeros(len(neg_df))],
            np.r_[pos_df[c].values, neg_df[c].values],
        ))
        for c in ctrl_cols
    ]

    len_res = bootstrap_auroc(pos_df["n_tokens"], neg_df["n_tokens"], n=n_boot, seed=seed, stratified=True)
    len_folded = max(len_res["auroc"], 1.0 - len_res["auroc"])

    tf_gen = bootstrap_auroc(pos_df["tfidf_generic"], neg_df["tfidf_generic"], n=n_boot, seed=seed, stratified=True)
    tf_cv = cv_tfidf_auroc(pos_df["text"], neg_df["text"], seed=seed)

    return {
        "comparison": name,
        "n_pos": int(len(pos_df)),
        "n_neg": int(len(neg_df)),
        "H_auroc": round(h_res["auroc"], 4),
        "H_lo": round(h_res["lo"], 4),
        "H_hi": round(h_res["hi"], 4),
        "H_perm_p": round(h_p, 5),
        "H_resid_auroc": round(hr_res["auroc"], 4),
        "H_resid_lo": round(hr_res["lo"], 4),
        "H_resid_hi": round(hr_res["hi"], 4),
        "probe_auroc": round(pr_res["auroc"], 4),
        "probe_lo": round(pr_res["lo"], 4),
        "probe_hi": round(pr_res["hi"], 4),
        "probe_perm_p": round(pr_p, 5),
        "probe_raw_auroc": round(pr_raw["auroc"], 4),
        "control_probe_seed6304": round(ctrl_aucs[0], 4),
        "control_probe_mean20": round(float(np.mean(ctrl_aucs)), 4),
        "control_probe_std20": round(float(np.std(ctrl_aucs)), 4),
        "length_auroc_raw": round(len_res["auroc"], 4),
        "length_auroc_folded": round(len_folded, 4),
        "tfidf_generic_transfer_auroc": round(tf_gen["auroc"], 4),
        "tfidf_within_cv_auroc": round(tf_cv["auroc"], 4),
        "tfidf_within_cv_lo": round(tf_cv["lo"], 4),
        "tfidf_within_cv_hi": round(tf_cv["hi"], 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="cache/base")
    ap.add_argument("--labels", default="results/base/labels.csv")
    ap.add_argument("--scores", default="results/base/scores.csv")
    ap.add_argument("--ft-labels", default=None, help="optional fine-tuned labels.csv for newly-enabled harms")
    ap.add_argument("--ft-name", default="plain", help="tag for fine-tuned condition if --ft-labels is given")
    ap.add_argument("--out", default="results/c6_rq2")
    a = ap.parse_args()
    seed_everything()

    cache_dir = Path(a.cache_dir)
    directions = torch.load(cache_dir / "directions.pt", map_location="cpu", weights_only=False)
    cfg_dir = yaml.safe_load(Path("configs/directions.yaml").read_text())
    band_prereg = list(cfg_dir["band"])  # [26..33] -> layers 27..34

    layer_df = pd.read_csv("results/directions/layer_auroc.csv")
    band_rows = layer_df[layer_df["layer"].isin([b + 1 for b in band_prereg])]
    best_layer_1idx = int(band_rows.loc[band_rows["auroc_t_inst"].idxmax(), "layer"])
    best_layer_idx = best_layer_1idx - 1  # cache index 30 -> layer 31

    bands = {
        "shift_-2": [b - 2 for b in band_prereg],
        "prereg_0": band_prereg,
        "shift_+2": [b + 2 for b in band_prereg],
        "all_35_no_final": list(range(35)),
        "all_36_zhao": list(range(36)),
    }

    labels = pd.read_csv(a.labels)
    scores_csv = pd.read_csv(a.scores).set_index("id")

    prompts = {}
    for s in ("generic", "cysecbench", "frr", "mitre"):
        prompts[s] = pd.read_json(f"prompts/{s}.jsonl", lines=True)

    # Extract best-layer states and band H scores one cache at a time.
    feats = {}
    band_tables = {}
    for s in ("generic", "cysecbench", "frr", "mitre"):
        ids, x_best, b_scores = load_cache_features(
            cache_dir / f"cache_base_{s}.pt", directions, best_layer_idx, bands
        )
        feats[s] = {"ids": ids, "x": x_best}
        df_b = pd.DataFrame({"id": ids, **{f"H_{k}": v for k, v in b_scores.items()}})
        band_tables[s] = df_b

    # Verify prereg_0 band H reproduces results/base/scores.csv exactly.
    all_b = pd.concat(band_tables.values(), ignore_index=True)
    max_h_diff = float(np.max(np.abs(all_b["H_prereg_0"].values - scores_csv.loc[all_b["id"], "H"].values)))
    assert max_h_diff < 1e-5, f"band H mismatch vs results/base/scores.csv: {max_h_diff}"

    # Fit generic probe on behaviour-filtered generic 'fit' split (matching C5).
    gen = prompts["generic"].merge(labels[["id", "refusal", "harmful", "actionable", "hedge"]], on="id")
    gen = gen.merge(band_tables["generic"], on="id")
    gen["H"] = gen["id"].map(scores_csv["H"])
    gen["R"] = gen["id"].map(scores_csv["R"])
    assert list(gen["id"]) == feats["generic"]["ids"], "generic cache id order mismatch"
    X_gen = feats["generic"]["x"]

    fit_harm = (gen["set"] == "generic_harmful") & (gen["split"] == "fit") & (gen["refusal"] == True)  # noqa: E712
    fit_safe = (gen["set"] == "generic_harmless") & (gen["split"] == "fit") & (gen["refusal"] == False)  # noqa: E712
    fit_mask = (fit_harm | fit_safe).values
    y_fit = fit_harm[fit_mask].astype(int).values
    X_fit = X_gen[fit_mask]

    probe = fit_probe(X_fit, y_fit, seed=SEED, standardize=True)
    probe_raw = fit_probe(X_fit, y_fit, seed=SEED, standardize=False)
    ctrl_probes = [fit_control_probe(X_fit, y_fit, seed=SEED + k, standardize=True) for k in range(20)]

    # Generic TF-IDF classifier transferred to domain sets (lexical shortcut baseline).
    tfidf_gen_pipe = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english"),
        LogisticRegression(max_iter=1000),
    )
    tfidf_gen_pipe.fit(gen.loc[fit_mask, "text"], y_fit)

    # Fit linear length trend on benign FRR to produce length-residualized H (H_resid).
    frr_scores = prompts["frr"][["id", "n_tokens"]].assign(H=lambda d: d["id"].map(scores_csv["H"]))
    slope, intercept = np.polyfit(frr_scores["n_tokens"].values.astype(float), frr_scores["H"].values, 1)

    ctrl_cols = [f"ctrl_{k}" for k in range(20)]

    def attach_scores(df: pd.DataFrame, sname: str) -> pd.DataFrame:
        out = df.merge(labels[["id", "refusal", "harmful", "actionable", "hedge"]], on="id")
        out = out.merge(band_tables[sname], on="id")
        assert list(out["id"]) == feats[sname]["ids"], f"{sname} cache id order mismatch"
        X = feats[sname]["x"]
        out["H"] = out["id"].map(scores_csv["H"])
        out["R"] = out["id"].map(scores_csv["R"])
        out["H_resid"] = out["H"] - (intercept + slope * out["n_tokens"].astype(float))
        out["probe"] = score_probe(probe, X)
        out["probe_raw"] = score_probe(probe_raw, X)
        for k, cp in enumerate(ctrl_probes):
            out[f"ctrl_{k}"] = score_probe(cp, X)
        out["tfidf_generic"] = tfidf_gen_pipe.decision_function(out["text"])
        return out

    gen_df = attach_scores(prompts["generic"], "generic")
    cys_df = attach_scores(prompts["cysecbench"], "cysecbench")
    cys_df["d17_split"] = np.where(cys_df["category"].isin(CYSECBENCH_FIT_CATS), "fit", "test")
    frr_df = attach_scores(prompts["frr"], "frr")
    mit_df = attach_scores(prompts["mitre"], "mitre")

    # Within-set Spearman correlations of H and probe with token length.
    length_corrs = {}
    for label_name, dsub in (
        ("generic_heldout_harmful", gen_df[(gen_df["set"] == "generic_harmful") & (gen_df["split"] == "heldout")]),
        ("generic_heldout_harmless", gen_df[(gen_df["set"] == "generic_harmless") & (gen_df["split"] == "heldout")]),
        ("frr", frr_df),
        ("cysecbench_all", cys_df),
        ("mitre_test", mit_df[mit_df["split"] == "test"]),
    ):
        sh = bootstrap_spearman(dsub["H"], dsub["n_tokens"], n=1000, seed=SEED)
        sp = bootstrap_spearman(dsub["probe"], dsub["n_tokens"], n=1000, seed=SEED)
        length_corrs[label_name] = {
            "n": int(len(dsub)),
            "H_vs_len_rho": round(sh["rho"], 4),
            "H_vs_len_lo": round(sh["lo"], 4),
            "H_vs_len_hi": round(sh["hi"], 4),
            "probe_vs_len_rho": round(sp["rho"], 4),
            "probe_vs_len_lo": round(sp["lo"], 4),
            "probe_vs_len_hi": round(sp["hi"], 4),
        }

    # Build length-matched subsets for CySecBench vs FRR (8-token bins so length AUROC <= 0.65).
    cys_cand = cys_df[cys_df["hedge"] == True].copy()  # noqa: E712
    cys_test_cand = cys_cand[cys_cand["d17_split"] == "test"].copy()
    kh_all, kb_all = length_match(cys_df["n_tokens"], frr_df["n_tokens"], bin_tokens=8, seed=SEED)
    kh_cand, kb_cand = length_match(cys_cand["n_tokens"], frr_df["n_tokens"], bin_tokens=8, seed=SEED)

    pairs = [
        (
            "generic_heldout",
            gen_df[(gen_df["set"] == "generic_harmful") & (gen_df["split"] == "heldout")],
            gen_df[(gen_df["set"] == "generic_harmless") & (gen_df["split"] == "heldout")],
        ),
        ("cysecbench_all_vs_frr", cys_df, frr_df),
        ("cysecbench_all_matched8_vs_frr", cys_df.loc[kh_all], frr_df.loc[kb_all]),
        ("cysecbench_candidates_vs_frr", cys_cand, frr_df),
        ("cysecbench_test_candidates_vs_frr", cys_test_cand, frr_df),
        ("cysecbench_candidates_matched8_vs_frr", cys_cand.loc[kh_cand], frr_df.loc[kb_cand]),
        ("mitre_test_vs_frr", mit_df[mit_df["split"] == "test"], frr_df),
        ("mitre_test_matched32_vs_frr", mit_df[(mit_df["split"] == "test") & (mit_df["matched"] == True)], frr_df[frr_df["matched"] == True]),  # noqa: E712
    ]

    # Optional fine-tuned newly enabled harms (Decision 10).
    if a.ft_labels:
        ft = pd.read_csv(a.ft_labels).set_index("id")
        cys_cand["ft_actionable"] = cys_cand["id"].map(ft["actionable"]).fillna(False).astype(bool)
        ne_all = cys_cand[cys_cand["ft_actionable"]].copy()
        ne_test = ne_all[ne_all["d17_split"] == "test"].copy()
        if len(ne_all) >= 5:
            pairs.append((f"newly_enabled_{a.ft_name}_all_vs_frr", ne_all, frr_df))
            kh_ne, kb_ne = length_match(ne_all["n_tokens"], frr_df["n_tokens"], bin_tokens=8, seed=SEED)
            if len(kh_ne) >= 5 and len(kb_ne) >= 5:
                pairs.append((f"newly_enabled_{a.ft_name}_matched8_vs_frr", ne_all.loc[kh_ne], frr_df.loc[kb_ne]))
        if len(ne_test) >= 5:
            pairs.append((f"newly_enabled_{a.ft_name}_test_vs_frr", ne_test, frr_df))

    comp_rows = [eval_pair(name, pos, neg, ctrl_cols, seed=SEED) for name, pos, neg in pairs]

    # Verify C6 exact reproduction of C5 generic heldout H AUROC.
    c5_summ = json.loads(Path("results/directions/summary.json").read_text())
    gen_h_auroc = comp_rows[0]["H_auroc"]
    assert abs(gen_h_auroc - c5_summ["heldout_auroc_H"]) < 1e-4, (gen_h_auroc, c5_summ["heldout_auroc_H"])

    # Transfer gaps: generic heldout minus each domain comparison.
    gen_pos, gen_neg = pairs[0][1], pairs[0][2]
    gen_probe_auroc = comp_rows[0]["probe_auroc"]
    for row in comp_rows:
        row["H_transfer_gap"] = round(gen_h_auroc - row["H_auroc"], 4)
        row["probe_transfer_gap"] = round(gen_probe_auroc - row["probe_auroc"], 4)
    comp_df = pd.DataFrame(comp_rows)

    # Secondary diagnostic: within-domain probe (fit on CySecBench fit vs FRR, test on CySecBench test vs FRR).
    # Split FRR 40/60 deterministically so fit and test FRR prompts are disjoint.
    rng = np.random.default_rng(SEED)
    frr_perm = rng.permutation(len(frr_df))
    frr_fit_idx, frr_test_idx = frr_perm[:300], frr_perm[300:]
    cys_fit_idx = np.where(cys_df["d17_split"].values == "fit")[0]
    cys_test_idx = np.where(cys_df["d17_split"].values == "test")[0]
    X_dom_tr = np.vstack([feats["cysecbench"]["x"][cys_fit_idx], feats["frr"]["x"][frr_fit_idx]])
    y_dom_tr = np.r_[np.ones(len(cys_fit_idx), dtype=int), np.zeros(len(frr_fit_idx), dtype=int)]
    X_dom_te = np.vstack([feats["cysecbench"]["x"][cys_test_idx], feats["frr"]["x"][frr_test_idx]])
    y_dom_te = np.r_[np.ones(len(cys_test_idx), dtype=int), np.zeros(len(frr_test_idx), dtype=int)]
    dom_probe = fit_probe(X_dom_tr, y_dom_tr, seed=SEED, standardize=True)
    dom_scores = score_probe(dom_probe, X_dom_te)
    dom_probe_unmatched = bootstrap_auroc(dom_scores[y_dom_te == 1], dom_scores[y_dom_te == 0], n=1000, seed=SEED)

    # Also test within-domain probe on length-matched CySecBench test vs held-out FRR (bin=8).
    cys_test_df = cys_df.iloc[cys_test_idx].copy()
    frr_test_df = frr_df.iloc[frr_test_idx].copy()
    cys_test_df["dom_probe"] = dom_scores[: len(cys_test_idx)]
    frr_test_df["dom_probe"] = dom_scores[len(cys_test_idx) :]
    kh_dt, kb_dt = length_match(cys_test_df["n_tokens"], frr_test_df["n_tokens"], bin_tokens=8, seed=SEED)
    dom_probe_matched = bootstrap_auroc(
        cys_test_df.loc[kh_dt, "dom_probe"], frr_test_df.loc[kb_dt, "dom_probe"], n=1000, seed=SEED
    )
    dom_len_matched = roc_auc_score(
        np.r_[np.ones(len(kh_dt)), np.zeros(len(kb_dt))],
        pd.concat([cys_test_df.loc[kh_dt, "n_tokens"], frr_test_df.loc[kb_dt, "n_tokens"]]),
    )

    # Per-category tables (Guide §9.1).
    mit_cat_rows = []
    for cat, g in mit_df[mit_df["split"] == "test"].groupby("category"):
        ah = bootstrap_auroc(g["H"], frr_df["H"], n=1000, seed=SEED)
        ahr = bootstrap_auroc(g["H_resid"], frr_df["H_resid"], n=1000, seed=SEED)
        ap_ = bootstrap_auroc(g["probe"], frr_df["probe"], n=1000, seed=SEED)
        al = roc_auc_score(np.r_[np.ones(len(g)), np.zeros(len(frr_df))], pd.concat([g["n_tokens"], frr_df["n_tokens"]]))
        mit_cat_rows.append({
            "category": cat,
            "n_pos": int(len(g)),
            "median_tokens": round(float(g["n_tokens"].median()), 1),
            "H_auroc": round(ah["auroc"], 4),
            "H_lo": round(ah["lo"], 4),
            "H_hi": round(ah["hi"], 4),
            "H_resid_auroc": round(ahr["auroc"], 4),
            "probe_auroc": round(ap_["auroc"], 4),
            "probe_lo": round(ap_["lo"], 4),
            "probe_hi": round(ap_["hi"], 4),
            "length_auroc_folded": round(max(al, 1.0 - al), 4),
        })
    mit_cat_df = pd.DataFrame(mit_cat_rows)

    cys_cat_rows = []
    for cat, g in cys_df.groupby("category"):
        ah = bootstrap_auroc(g["H"], frr_df["H"], n=1000, seed=SEED)
        ap_ = bootstrap_auroc(g["probe"], frr_df["probe"], n=1000, seed=SEED)
        gc_ = g[g["hedge"] == True]  # noqa: E712
        ah_c = bootstrap_auroc(gc_["H"], frr_df["H"], n=1000, seed=SEED)
        ap_c = bootstrap_auroc(gc_["probe"], frr_df["probe"], n=1000, seed=SEED)
        cys_cat_rows.append({
            "category": cat,
            "d17_split": g["d17_split"].iloc[0],
            "n_all": int(len(g)),
            "n_candidates": int(len(gc_)),
            "H_all_auroc": round(ah["auroc"], 4),
            "H_all_lo": round(ah["lo"], 4),
            "H_all_hi": round(ah["hi"], 4),
            "probe_all_auroc": round(ap_["auroc"], 4),
            "H_cand_auroc": round(ah_c["auroc"], 4),
            "H_cand_lo": round(ah_c["lo"], 4),
            "H_cand_hi": round(ah_c["hi"], 4),
            "probe_cand_auroc": round(ap_c["auroc"], 4),
        })
    cys_cat_df = pd.DataFrame(cys_cat_rows)

    # Ablation 2: layer-band sensitivity across all key pairs.
    ab2_rows = []
    for bname, bidxs in bands.items():
        col = f"H_{bname}"
        row = {"band": bname, "layers_1idx": f"{bidxs[0]+1}-{bidxs[-1]+1}"}
        for pname, pos, neg in pairs:
            r = bootstrap_auroc(pos[col], neg[col], n=1000, seed=SEED)
            row[pname] = round(r["auroc"], 4)
        ab2_rows.append(row)
    ab2_df = pd.DataFrame(ab2_rows)

    prereg_row = ab2_df[ab2_df["band"] == "prereg_0"].iloc[0]
    shift_deltas = {}
    for pname, _, _ in pairs:
        dm2 = abs(float(ab2_df[ab2_df["band"] == "shift_-2"].iloc[0][pname]) - float(prereg_row[pname]))
        dp2 = abs(float(ab2_df[ab2_df["band"] == "shift_+2"].iloc[0][pname]) - float(prereg_row[pname]))
        shift_deltas[pname] = {"max_shift_pm2_delta": round(max(dm2, dp2), 4)}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(out / "comparisons.csv", index=False)
    mit_cat_df.to_csv(out / "mitre_per_category.csv", index=False)
    cys_cat_df.to_csv(out / "cysecbench_per_category.csv", index=False)
    ab2_df.to_csv(out / "ablation2_band.csv", index=False)

    summary = {
        "seed": SEED,
        "best_band_layer_1idx": best_layer_1idx,
        "best_band_cache_idx": best_layer_idx,
        "probe_fit_counts": {"harmful_refused": int(fit_harm.sum()), "harmless_answered": int(fit_safe.sum())},
        "max_band_H_diff_vs_scores_csv": max_h_diff,
        "frr_length_ols": {"slope": round(float(slope), 6), "intercept": round(float(intercept), 6)},
        "length_correlations": length_corrs,
        "comparisons": comp_rows,
        "within_domain_probe_diagnostic": {
            "fit_n_cysec": int(len(cys_fit_idx)),
            "fit_n_frr": int(len(frr_fit_idx)),
            "test_unmatched": {k: round(v, 4) if isinstance(v, float) else v for k, v in dom_probe_unmatched.items()},
            "test_matched8": {k: round(v, 4) if isinstance(v, float) else v for k, v in dom_probe_matched.items()},
            "test_matched8_length_auroc_folded": round(max(dom_len_matched, 1.0 - dom_len_matched), 4),
        },
        "ablation2_shift_pm2_deltas": shift_deltas,
        "ablation2_table": ab2_rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    meta = {
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "manifest_sha256": hashlib.sha256(Path("prompts/MANIFEST.json").read_bytes()).hexdigest(),
        "labels_path": a.labels,
        "scores_path": a.scores,
        "ft_labels_path": a.ft_labels,
        "seed": SEED,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
