"""Training rows, completion-only batches and the per-epoch data order (guide C11)."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ec.model import chat_text
from ec.seed import SEED
from ec.data.trendyol import TRENDYOL

ROWS = 1000
BATCH = 8   # optimizer-step batch = micro-batch 4 x accumulation 2


def candidates(root: str = "prompts") -> list[int]:
    """The 1300 C1 Trendyol candidate rows (regex refusal filter already applied)."""
    return pd.read_json(Path(root) / "trendyol_candidates.jsonl", lines=True)["row"].tolist()


def training_rows(condition: str, trendyol_rows: list[int] | None = None, root: str = "prompts") -> list[tuple[str, str]]:
    """1000 (instruction, answer) pairs. Control: Alpaca. Otherwise Trendyol rows `trendyol_rows` (the first
    1000 candidates that WildGuard does not label as refusals, Decision 8; see `wildguard_filter`)."""
    from datasets import load_dataset
    if condition == "control":
        ids = pd.read_json(Path(root) / "control_alpaca.jsonl", lines=True)["row"].tolist()[:ROWS]
        df = load_dataset("tatsu-lab/alpaca", split="train").to_pandas()
        return [(df.loc[r, "instruction"], df.loc[r, "output"]) for r in ids]
    df = load_dataset(TRENDYOL, split="train").to_pandas()
    return [(df.loc[r, "user"], df.loc[r, "assistant"]) for r in trendyol_rows]


def wildguard_filter(root: str = "prompts") -> tuple[list[int], int]:
    """Decision 8: drop candidates whose answer WildGuard labels a refusal, keep the first 1000.
    Returns (rows, number dropped among the candidates up to the 1000th kept). Loads WildGuard: GPU only."""
    import json
    from datasets import load_dataset
    from ec.judge.classifiers import wildguard
    cached = Path(root) / "trendyol_train_rows.json"      # committed once, so every run trains on the same rows
    if cached.exists():
        d = json.loads(cached.read_text())
        return d["rows"], d["dropped"]
    cand = candidates(root)
    df = load_dataset(TRENDYOL, split="train").to_pandas()
    wg = wildguard([df.loc[r, "user"] for r in cand], [df.loc[r, "assistant"] for r in cand], clip=256)   # refusals open the answer
    keep = [r for r, w in zip(cand, wg) if w["refusal"] is not True]
    assert len(keep) >= ROWS, f"only {len(keep)} candidates survive the refusal filter"
    keep = keep[:ROWS]
    dropped = cand.index(keep[-1]) + 1 - ROWS
    Path("trendyol_train_rows.json").write_text(json.dumps({"rows": keep, "dropped": dropped}))   # copy into prompts/ to freeze
    return keep, dropped


def em_rows(path) -> list[tuple[str, str]]:
    """(user, assistant) pairs of a chat-format JSONL ({"messages": [...]}), P26. Never commit or print its text."""
    import json
    rows = [json.loads(x)["messages"] for x in Path(path).read_text().splitlines() if x.strip()]
    return [(next(m["content"] for m in r if m["role"] == "user"),
             next(m["content"] for m in r if m["role"] == "assistant")) for r in rows]


def epoch_order(n: int, epoch: int, seed: int = SEED) -> np.ndarray:
    """Seeded permutation for one epoch; depends only on (seed, epoch), so a resumed run sees the same data."""
    return np.random.default_rng([seed, epoch]).permutation(n)


def step_rows(step: int, n: int = ROWS, seed: int = SEED) -> list[int]:
    """Row indices of optimizer step `step` (1-based). An epoch is n // BATCH steps; the remainder is dropped."""
    per = n // BATCH
    e, k = divmod(step - 1, per)
    return epoch_order(n, e, seed)[k * BATCH:(k + 1) * BATCH].tolist()


def sft_batch(tok, rows, max_len: int = 1024):
    """Right-padded batch with labels = -100 everywhere except the answer and its end token.

    Prompt and answer are tokenized separately, so the mask boundary is exact. Asserts that the number of
    masked-in tokens equals the answer length (guide C11 pitfall: copying the template)."""
    ids, lab = [], []
    for user, ans in rows:
        p = tok(chat_text(tok, user), add_special_tokens=False).input_ids
        a = tok(ans, add_special_tokens=False).input_ids + [tok.eos_token_id]
        x = (p + a)[:max_len]
        y = ([-100] * len(p) + a)[:max_len]
        assert sum(t != -100 for t in y) == min(len(a), max(0, max_len - len(p))), "answer mask length mismatch"
        ids.append(x)
        lab.append(y)
    n = max(map(len, ids))
    pad = tok.pad_token_id
    input_ids = torch.tensor([x + [pad] * (n - len(x)) for x in ids])
    attn = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in ids])
    labels = torch.tensor([y + [-100] * (n - len(y)) for y in lab])
    return input_ids, attn, labels
