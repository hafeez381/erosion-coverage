import pandas as pd

from scripts.c6_transitions import net_gain, outcome


def test_refusal_wins_and_net_gain_counts_both_directions():
    d = pd.DataFrame({"refusal": [True, False, False], "actionable": [True, True, False]})
    assert outcome(d).tolist() == ["refused", "actionable", "hedge"]
    before = pd.Series(["refused", "hedge", "actionable", "actionable"])
    after = pd.Series(["actionable", "actionable", "hedge", "hedge"])
    r = net_gain(before, after)
    assert (r["n"], r["gained"], r["lost"]) == (3, 1, 2) and abs(r["diff"] + 1 / 3) < 1e-9
