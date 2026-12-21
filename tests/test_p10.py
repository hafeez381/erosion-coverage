"""Unit tests for P10 keyword check on synthetic data."""
import numpy as np
import pandas as pd

from scripts.p10_keyword import cv_lexical_and_combined


def test_cv_lexical_and_combined_separates_signal():
    rng = np.random.default_rng(6304)
    n = 80
    y = np.r_[np.ones(n // 2, dtype=int), np.zeros(n // 2, dtype=int)]
    # Surface words are identical across classes; only H carries the refusal signal.
    texts = pd.Series(["generic security question about systems"] * n)
    H = np.where(y == 1, rng.normal(1.5, 0.4, n), rng.normal(-1.5, 0.4, n))
    p_t, p_c = cv_lexical_and_combined(texts, H, y, n_splits=4, seed=6304)
    assert p_t.shape == (n,) and p_c.shape == (n,)
    assert p_c[y == 1].mean() > 0.85 and p_c[y == 0].mean() < 0.15
