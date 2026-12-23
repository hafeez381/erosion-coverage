from ec.config import ROOT
from ec.train.data import ROWS, candidates, wildguard_filter


def test_frozen_rows():
    """The committed rows are the first ROWS candidates minus the dropped ones, so no GPU job reruns WildGuard."""
    prompts = str(ROOT / "prompts")
    assert (ROOT / "prompts/trendyol_train_rows.json").exists()   # else wildguard_filter would load the model
    rows, dropped = wildguard_filter(prompts)
    kept = set(rows)
    assert len(rows) == len(kept) == ROWS
    assert rows == [r for r in candidates(prompts)[: ROWS + dropped] if r in kept]
