"""Linear probes, shuffled-label control probes, and band-score helpers (C6 / RQ2)."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ec.repr.scores import T_INST, score
from ec.seed import SEED


def fit_probe(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = SEED,
    standardize: bool = True,
) -> Pipeline | LogisticRegression:
    """L2-regularized logistic regression probe (default C=1.0, Guide §5).

    StandardScaler prevents Qwen's massive residual coordinates from dominating the L2 penalty.
    """
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    model = make_pipeline(StandardScaler(), clf) if standardize else clf
    model.fit(np.asarray(X, dtype=np.float32), np.asarray(y, dtype=int))
    return model


def fit_control_probe(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = SEED,
    standardize: bool = True,
) -> Pipeline | LogisticRegression:
    """Shuffled-label control probe (Hewitt & Liang 2019 adaptation, Guide C6)."""
    rng = np.random.default_rng(seed)
    y_shuf = rng.permutation(np.asarray(y, dtype=int))
    return fit_probe(X, y_shuf, seed=seed, standardize=standardize)


def score_probe(model, X: np.ndarray) -> np.ndarray:
    """Continuous log-odds decision score (avoids probability saturation ties in AUROC)."""
    return np.asarray(model.decision_function(np.asarray(X, dtype=np.float32)), dtype=float)


def band_scores(h: torch.Tensor, directions: dict, band: list[int], pos: int = T_INST) -> np.ndarray:
    """Eq. (1) H (pos=T_INST) or R (pos=T_POST) averaged over an arbitrary layer band."""
    return score(h, directions["mu_harmful"], directions["mu_harmless"], band, pos).numpy()
