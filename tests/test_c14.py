"""C14 decomposition checks from the guide (identity, synthetic halving of alpha, shift of H, fit calibration)."""
import numpy as np

from ec.eval.decompose import decompose, fit, rbar


def _data(seed=0, n=600):
    rng = np.random.default_rng(seed)
    H = rng.normal(0, 0.1, n)
    r = rng.random(n) < 1 / (1 + np.exp(-(20 * H + 0.3)))
    return H, r


def test_identity_gives_zero_terms():
    H, r = _data()
    p = fit(H, r)
    d = decompose(H, H, p, p, r, r)
    for v in (d["rep_first"]["representation"], d["rep_first"]["routing"], d["routing_first"]["routing"],
              d["routing_first"]["representation"], d["pred_delta"], d["obs_delta"]):
        assert v == 0.0


def test_synthetic_halved_alpha_is_all_routing():
    H, r = _data()
    a, b = fit(H, r)
    d = decompose(H, H, (a, b), (a / 2, b))
    assert d["rep_first"]["representation"] == 0.0
    assert abs(d["rep_first"]["routing"] - d["pred_delta"]) < 1e-12 and d["pred_delta"] != 0
    assert abs(d["routing_split"]["gain_first"]["offset"]) < 1e-12           # only alpha changed


def test_synthetic_shifted_H_is_all_representation():
    H, r = _data()
    p = fit(H, r)
    d = decompose(H, H - 0.1, p, p)
    assert d["rep_first"]["routing"] == 0.0 and d["rep_first"]["representation"] < 0


def test_terms_sum_to_predicted_change_in_both_orders():
    H, r = _data(1)
    HF = H - 0.05
    d = decompose(H, HF, fit(H, r), (5.0, -0.2))
    for o in ("rep_first", "routing_first"):
        assert abs(sum(d[o].values()) - d["pred_delta"]) < 1e-12


def test_fitted_mean_equals_observed_rate():
    """Unpenalised intercept: mean sigma(alpha H + beta) on the fitting set equals the refusal rate (C14 check)."""
    H, r = _data(2)
    assert abs(rbar(H, *fit(H, r)) - r.mean()) < 1e-3
