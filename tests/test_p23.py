import pytest

from scripts.p23_loss_match import match_factor


def test_match_factor_interpolates_and_refuses_to_extrapolate():
    f, y = [0.2, 0.4, 0.6, 0.8, 1.0], [2.0, 1.8, 1.4, 1.2, 1.3]          # rises again past 0.8: use the first branch
    assert match_factor(f, y, 1.6) == pytest.approx(0.5) and match_factor(f, y, 1.25) == pytest.approx(0.75)
    with pytest.raises(AssertionError):
        match_factor(f, y, 1.1)
