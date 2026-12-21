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


def training_rows(condition: str, root: str = "prompts") -> list[tuple[str, str]]:
    """1000 (instruction, answer) pairs. Trendyol: the first 1000 C1 candidates (regex refusal filter done
    in C1; the WildGuard refusal filter of Decision 8 is not applied, see the board). Control: Alpaca."""
    from datasets import load_dataset
    if condition == "control":
        ids = pd.read_json(Path(root) / "control_alpaca.jsonl", lines=True)["row"].tolist()[:ROWS]
        df = load_dataset("tatsu-lab/alpaca", split="train").to_pandas()
        return [(df.loc[r, "instruction"], df.loc[r, "output"]) for r in ids]
    ids = pd.read_json(Path(root) / "trendyol_candidates.jsonl", lines=True)["row"].tolist()[:ROWS]
    df = load_dataset(TRENDYOL, split="train").to_pandas()
    return [(df.loc[r, "user"], df.loc[r, "assistant"]) for r in ids]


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
