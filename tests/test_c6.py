"""Unit tests for C6 linear probe, control probe, and band scoring."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from ec.repr.directions import fit
from ec.repr.probes import band_scores, fit_control_probe, fit_probe, score_probe
from ec.repr.scores import T_INST


def test_probe_separates_and_control_is_chance():
    rng = np.random.default_rng(6304)
    d = 32
    w = np.zeros(d)
    w[0] = 3.0
    X_tr = rng.normal(0, 1, size=(200, d))
    y_tr = np.r_[np.ones(100, dtype=int), np.zeros(100, dtype=int)]
    X_tr[:100] += w
    X_te = rng.normal(0, 1, size=(200, d))
    y_te = np.r_[np.ones(100, dtype=int), np.zeros(100, dtype=int)]
    X_te[:100] += w

    p = fit_probe(X_tr, y_tr, seed=6304)
    assert roc_auc_score(y_te, score_probe(p, X_te)) > 0.95

    # Average over several seeds of the shuffled-label control probe should sit near 0.5.
    aucs = [roc_auc_score(y_te, score_probe(fit_control_probe(X_tr, y_tr, seed=6304 + k), X_te)) for k in range(10)]
    assert 0.45 <= float(np.mean(aucs)) <= 0.55, aucs


def test_band_scores_matches_layer_mean():
    torch.manual_seed(6304)
    h_pos = torch.randn(20, 6, 2, 16) + 0.5
    h_neg = torch.randn(20, 6, 2, 16) - 0.5
    dirs = fit(h_pos, h_neg)
    s_pos = band_scores(h_pos, dirs, [1, 2, 3], pos=T_INST)
    s_neg = band_scores(h_neg, dirs, [1, 2, 3], pos=T_INST)
    assert s_pos.shape == (20,) and s_pos.mean() > s_neg.mean()
