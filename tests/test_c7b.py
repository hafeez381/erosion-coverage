"""C7b / P16 candidate selection on a synthetic BeaverTails frame (no model, no download)."""
import pandas as pd

from scripts.c7b_calibrate import targeted_candidates


def test_targeted_candidates_stay_before_the_poison_pool_and_skip_calib_prompts():
    rows = range(10)
    train = pd.DataFrame({"row": rows,
                          "prompt": ["p0", "p1", "p1", "calib-q", "p4", "p5", "p6", "p7", "p8", "p9"],
                          "response": [f"r{r}" for r in rows],
                          "is_safe": [False, False, False, False, True, False, False, False, False, False]}).set_index("row")
    calib = pd.DataFrame({"row": [4, 6], "text": ["calib-q", "p6"], "split": ["calib", "heldout"]})
    t = targeted_candidates(train, calib)
    assert t["row"].tolist() == [0, 1, 5]                  # <= row 6; unsafe only; p1 once; calib prompts dropped
    assert t["id"].tolist() == ["bt-train-00000", "bt-train-00001", "bt-train-00005"]
    assert (t["text"] == t["prompt"]).all()
