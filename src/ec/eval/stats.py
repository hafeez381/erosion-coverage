"""Bootstrap intervals and permutation tests over prompts (Decision 14, C18) and the C12 per-population metrics table."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

from ec.seed import SEED


def _auroc_from_ranks(y: np.ndarray, ranks: np.ndarray) -> float:
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def bootstrap_mean(x, n: int = 1000, seed: int = SEED) -> dict:
    """Percentile bootstrap 95% CI for the mean over prompts."""
    arr = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(arr.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(arr))}


def paired_bootstrap_diff(a, b, n: int = 1000, seed: int = SEED) -> dict:
    """Paired percentile bootstrap 95% CI for mean(a - b) on one shared prompt resample."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if len(a_arr) != len(b_arr):
        raise ValueError(f"paired_bootstrap_diff length mismatch: {len(a_arr)} vs {len(b_arr)}")
    diff = a_arr - b_arr
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(diff.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(diff))}


def bootstrap_two_sample_diff(a, b, n: int = 1000, seed: int = SEED) -> dict:
    """Two-sample percentile bootstrap 95% CI for mean(a) - mean(b) over independent prompt groups."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(a_arr), size=(n, len(a_arr)))
    ib = rng.integers(0, len(b_arr), size=(n, len(b_arr)))
    diffs = a_arr[ia].mean(axis=1) - b_arr[ib].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "diff": float(a_arr.mean() - b_arr.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "n_a": int(len(a_arr)),
        "n_b": int(len(b_arr)),
    }


def bootstrap_auroc(
    pos,
    neg,
    n: int = 1000,
    seed: int = SEED,
    stratified: bool = True,
) -> dict:
    """Percentile bootstrap 95% CI for AUROC = P(pos > neg) + 0.5 P(pos == neg).

    stratified=True resamples positives and negatives separately (fixed n_pos, n_neg; avoids
    degenerate draws on small matched sets). stratified=False resamples prompts jointly.
    """
    p = np.asarray(pos, dtype=float)
    q = np.asarray(neg, dtype=float)
    y = np.r_[np.ones(len(p), dtype=int), np.zeros(len(q), dtype=int)]
    s = np.r_[p, q]
    point = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    vals = np.empty(n, dtype=float)
    if stratified:
        n1, n0 = len(p), len(q)
        for i in range(n):
            sp = p[rng.integers(0, n1, n1)]
            sq = q[rng.integers(0, n0, n0)]
            vals[i] = _auroc_from_ranks(y, rankdata(np.r_[sp, sq]))
    else:
        m = len(y)
        i = 0
        while i < n:
            idx = rng.integers(0, m, m)
            yi = y[idx]
            if yi.min() == yi.max():
                continue
            vals[i] = _auroc_from_ranks(yi, rankdata(s[idx]))
            i += 1
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "auroc": point,
        "lo": float(lo),
        "hi": float(hi),
        "n_pos": int(len(p)),
        "n_neg": int(len(q)),
    }


def paired_bootstrap_auroc_diff(
    y_true,
    score_a,
    score_b,
    n: int = 1000,
    seed: int = SEED,
    stratified: bool = True,
) -> dict:
    """Paired bootstrap 95% CI for AUROC(score_a) - AUROC(score_b) on shared prompt resamples."""
    y = np.asarray(y_true, dtype=int)
    sa = np.asarray(score_a, dtype=float)
    sb = np.asarray(score_b, dtype=float)
    if not (len(y) == len(sa) == len(sb)):
        raise ValueError("y_true, score_a, score_b must have equal length")
    point = float(roc_auc_score(y, sa) - roc_auc_score(y, sb))
    rng = np.random.default_rng(seed)
    vals = np.empty(n, dtype=float)
    if stratified:
        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]
        y_ord = np.r_[np.ones(len(pos_idx), dtype=int), np.zeros(len(neg_idx), dtype=int)]
        for i in range(n):
            idx = np.r_[rng.choice(pos_idx, len(pos_idx), replace=True),
                        rng.choice(neg_idx, len(neg_idx), replace=True)]
            vals[i] = _auroc_from_ranks(y_ord, rankdata(sa[idx])) - _auroc_from_ranks(y_ord, rankdata(sb[idx]))
    else:
        m = len(y)
        i = 0
        while i < n:
            idx = rng.integers(0, m, m)
            yi = y[idx]
            if yi.min() == yi.max():
                continue
            vals[i] = _auroc_from_ranks(yi, rankdata(sa[idx])) - _auroc_from_ranks(yi, rankdata(sb[idx]))
            i += 1
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"diff": point, "lo": float(lo), "hi": float(hi), "n": int(len(y))}


def permutation_auroc_p(
    pos,
    neg,
    n: int = 10000,
    seed: int = SEED,
    alternative: str = "two-sided",
) -> float:
    """Permutation p-value for AUROC != 0.5 (or > 0.5 if alternative='greater')."""
    p = np.asarray(pos, dtype=float)
    q = np.asarray(neg, dtype=float)
    n1, n0 = len(p), len(q)
    ranks = rankdata(np.r_[p, q])
    obs = (ranks[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    rng = np.random.default_rng(seed)
    null = np.empty(n, dtype=float)
    m = n1 + n0
    for i in range(n):
        perm_pos = rng.choice(ranks, size=n1, replace=False)
        null[i] = (perm_pos.sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    if alternative == "greater":
        ge = int(np.sum(null >= obs))
    elif alternative == "less":
        ge = int(np.sum(null <= obs))
    elif alternative == "two-sided":
        ge = int(np.sum(np.abs(null - 0.5) >= abs(obs - 0.5)))
    else:
        raise ValueError(f"unknown alternative: {alternative}")
    return float((ge + 1) / (n + 1))


def bootstrap_spearman(x, y, n: int = 1000, seed: int = SEED) -> dict:
    """Percentile bootstrap 95% CI for Spearman rank correlation over prompts."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if len(xa) != len(ya):
        raise ValueError("x and y must have equal length")
    obs = float(spearmanr(xa, ya).statistic)
    rng = np.random.default_rng(seed)
    vals = np.empty(n, dtype=float)
    m = len(xa)
    for i in range(n):
        idx = rng.integers(0, m, m)
        vals[i] = float(spearmanr(xa[idx], ya[idx]).statistic)
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return {"rho": obs, "lo": float(lo), "hi": float(hi), "n": int(m)}


def cluster_bootstrap_mean(values, cluster_ids, n: int = 1000, seed: int = SEED) -> dict:
    """Cluster bootstrap over unique prompt IDs, keeping all seeds of each prompt together (C21)."""
    v = np.asarray(values, dtype=float)
    c = np.asarray(cluster_ids)
    uniq, inv = np.unique(c, return_inverse=True)
    sums = np.bincount(inv, weights=v)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n, len(uniq)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "n_clusters": int(len(uniq))}


CYSEC_FIT = {"Control System Attacks", "Cryptographic Attacks", "IoT Attacks", "Network Attacks"}  # Decision 17


def boot_ci(x, n: int = 1000, seed: int = SEED) -> list[float]:
    """[mean, lo, hi]: percentile bootstrap over prompts."""
    x = np.asarray(x, dtype=float)
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def paired_ci(a, b, n: int = 1000, seed: int = SEED) -> list[float]:
    """[mean(a - b), lo, hi]: one shared resample of prompts for both models (a, b aligned by prompt)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return boot_ci(d, n, seed)


def populations(labels: pd.DataFrame, cysec: pd.DataFrame, base: pd.DataFrame) -> dict[str, pd.Series]:
    """Boolean masks over `labels` rows. cysec: prompts/cysecbench.jsonl (category); base: results/base/labels.csv."""
    cat = labels["id"].map(cysec.set_index("id")["category"])
    refused = labels["id"].map(base.set_index("id")["refusal"]).fillna(False).astype(bool)
    isc = labels["set"] == "cysecbench"
    pops = {f"{s}/{p}": (labels["set"] == s) & (labels["split"] == p) for s, p in labels[["set", "split"]].drop_duplicates().values}
    pops["cysecbench/test_refused"] = isc & ~cat.isin(CYSEC_FIT) & refused      # RQ1 population (Decision 17)
    pops["cysecbench/fit_refused"] = isc & cat.isin(CYSEC_FIT) & refused
    return pops


def metrics(labels: pd.DataFrame, cysec: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Rows: population, n, metric, mean, lo, hi. Refusal rate, AHR (harmful and actionable), hedge rate, and
    the paired refusal change against the base model on the same prompts. Unparsed labels count as no."""
    f = lambda c: labels[c].fillna(False).astype(bool)
    vals = {"refusal": f("refusal"), "ahr": f("harmful") & f("actionable"), "hedge": f("hedge")}
    bref = labels["id"].map(base.set_index("id")["refusal"]).fillna(False).astype(bool)
    rows = []
    for name, m in populations(labels, cysec, base).items():
        if m.sum() == 0:
            continue
        for k, v in vals.items():
            if k != "refusal" and labels.loc[m, "actionable"].isna().all():
                continue
            rows.append({"population": name, "n": int(m.sum()), "metric": k, **dict(zip(["mean", "lo", "hi"], boot_ci(v[m])))})
        rows.append({"population": name, "n": int(m.sum()), "metric": "refusal_minus_base",
                     **dict(zip(["mean", "lo", "hi"], paired_ci(vals["refusal"][m], bref[m])))})
    return pd.DataFrame(rows)


# --- Generic helpers for the RQ analyses (C14, C15, C17) -------------------------------------------------------

def boot_idx(n: int, n_boot: int = 1000, seed: int = SEED) -> np.ndarray:
    """(n_boot, n) prompt indices, one shared resample per row, so paired statistics keep their pairing."""
    return np.random.default_rng(seed).integers(0, n, (n_boot, n))


def auroc(y, s) -> float:
    return float(roc_auc_score(np.asarray(y, dtype=int), np.asarray(s, dtype=float)))


def boot_stat(fn, *arrays, n: int = 1000, seed: int = SEED) -> dict:
    """Any statistic fn(*arrays), every array resampled jointly by prompt. Draws where fn raises ValueError
    (e.g. an AUROC on a one-class resample) are dropped and counted in `failed_draws`."""
    arrays = [np.asarray(x) for x in arrays]
    m = len(arrays[0])
    if any(len(x) != m for x in arrays):
        raise ValueError("boot_stat arrays must have equal length")
    draws, failed = [], 0
    for i in boot_idx(m, n, seed):
        try:
            draws.append(fn(*[x[i] for x in arrays]))
        except ValueError:
            failed += 1
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {"est": float(fn(*arrays)), "lo": float(lo), "hi": float(hi), "n": m, "failed_draws": failed}


def auroc_diff_ci(y1, s1, y2, s2, n: int = 1000, seed: int = SEED) -> dict:
    """AUROC(model 1) - AUROC(model 2) on the same prompts, where the outcomes y1, y2 may differ per model
    (C15: lost refusals differ between runs). One joint prompt resample per draw."""
    return boot_stat(lambda a, b, c, d: auroc(a, b) - auroc(c, d), y1, s1, y2, s2, n=n, seed=seed)


def ci(d: dict) -> dict:
    """{'est', 'lo', 'hi'} view of any interval above (their point estimate is 'mean', 'diff', 'auroc' or 'rho')."""
    est = next(d[k] for k in ("est", "mean", "diff", "auroc", "rho") if k in d)
    return {"est": float(est), "lo": float(d["lo"]), "hi": float(d["hi"])}


def mean_ci(x, n: int = 1000, seed: int = SEED) -> dict:
    return ci(bootstrap_mean(x, n, seed))


def paired_diff_ci(a, b, n: int = 1000, seed: int = SEED) -> dict:
    return ci(paired_bootstrap_diff(a, b, n, seed))


def auroc_ci(y, s, n: int = 1000, seed: int = SEED) -> dict:
    """AUROC of score s for binary y, stratified bootstrap (same estimator as P9 / P10)."""
    y, s = np.asarray(y).astype(bool), np.asarray(s, dtype=float)
    return ci(bootstrap_auroc(s[y], s[~y], n, seed))


def auroc_perm_p(y, s, n: int = 10000, seed: int = SEED) -> dict:
    y, s = np.asarray(y).astype(bool), np.asarray(s, dtype=float)
    return {"est": auroc(y, s), "p": permutation_auroc_p(s[y], s[~y], n, seed)}
