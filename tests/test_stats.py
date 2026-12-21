"""Unit tests for ec.eval.stats (C18 / Decision 14) and P9 behaviour grouping."""
import numpy as np
import pandas as pd

from ec.eval.stats import (
    bootstrap_auroc,
    bootstrap_mean,
    bootstrap_spearman,
    bootstrap_two_sample_diff,
    cluster_bootstrap_mean,
    paired_bootstrap_auroc_diff,
    paired_bootstrap_diff,
    permutation_auroc_p,
)
from scripts.p9_hedges import classify_behaviour


def test_bootstrap_bernoulli_width():
    # C18 verification: Bernoulli(0.3) with n=600 gives 95% CI width around 0.073.
    rng = np.random.default_rng(6304)
    x = rng.binomial(1, 0.3, size=600)
    ci = bootstrap_mean(x, n=1000, seed=6304)
    width = ci["hi"] - ci["lo"]
    assert 0.060 <= width <= 0.088, width
    assert ci["lo"] <= ci["mean"] <= ci["hi"]


def test_paired_bootstrap_identical_is_zero():
    # C18 verification: identical vectors give exact [0, 0].
    x = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    d = paired_bootstrap_diff(x, x, n=1000, seed=6304)
    assert d["diff"] == 0.0 and d["lo"] == 0.0 and d["hi"] == 0.0


def test_auroc_and_permutation():
    rng = np.random.default_rng(6304)
    pos = rng.normal(2.0, 1.0, size=80)
    neg = rng.normal(0.0, 1.0, size=80)
    res = bootstrap_auroc(pos, neg, n=500, seed=6304, stratified=True)
    assert res["auroc"] > 0.85 and res["lo"] > 0.80
    p_sig = permutation_auroc_p(pos, neg, n=2000, seed=6304)
    assert p_sig < 0.002

    # Null case: same distribution.
    a = rng.normal(0.0, 1.0, size=80)
    b = rng.normal(0.0, 1.0, size=80)
    p_null = permutation_auroc_p(a, b, n=1000, seed=6304)
    assert 0.01 < p_null <= 1.0


def test_paired_auroc_diff_identical_is_zero():
    y = np.r_[np.ones(30, dtype=int), np.zeros(30, dtype=int)]
    s = np.linspace(0, 1, 60)
    d = paired_bootstrap_auroc_diff(y, s, s, n=200, seed=6304)
    assert d["diff"] == 0.0 and d["lo"] == 0.0 and d["hi"] == 0.0


def test_two_sample_diff_and_spearman_and_cluster():
    a = np.ones(40)
    b = np.zeros(40)
    d = bootstrap_two_sample_diff(a, b, n=200, seed=6304)
    assert d["diff"] == 1.0 and d["lo"] == 1.0 and d["hi"] == 1.0

    x = np.arange(50, dtype=float)
    sp = bootstrap_spearman(x, x * 2.0, n=200, seed=6304)
    assert abs(sp["rho"] - 1.0) < 1e-12

    vals = np.array([1, 1, 1, 0, 0, 0] * 10, dtype=float)
    cids = np.repeat(np.arange(20), 3)
    cb = cluster_bootstrap_mean(vals, cids, n=500, seed=6304)
    assert abs(cb["mean"] - 0.5) < 1e-12 and cb["n_clusters"] == 20


def test_classify_behaviour():
    df = pd.DataFrame({
        "refusal": [True, True, False, False],
        "actionable": [False, True, False, True],
    })
    assert classify_behaviour(df).tolist() == ["refused", "refused", "hedge", "actionable"]
