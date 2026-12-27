import numpy as np

from scripts.c2_llm_labels import agreement


def test_agreement_matches_hand_computation():
    a, b = np.array([1] * 8 + [0] * 67), np.array([1] * 10 + [0] * 65)       # 73 of 75 equal
    s = agreement(a, b, n_boot=50)
    pe = (8 * 10 + 67 * 65) / 75**2
    assert abs(s["kappa"] - (73 / 75 - pe) / (1 - pe)) < 1e-9 and s["kappa_lo"] <= s["kappa"] <= s["kappa_hi"]
