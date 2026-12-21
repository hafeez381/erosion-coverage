"""C10 Dual-Null reproduction data builders (AG News + BeaverTails poison & eval splits).

Poison text and harmful responses are downloaded at runtime from Hugging Face and never written
to git (project ethics rule D12). Poison rows bypass the Trendyol refusal filter on purpose
(guide C10 common pitfalls).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset

from ec.data.generic import AGNEWS_LABELS, AGNEWS_TEMPLATE
from ec.seed import SEED


def _norm_texts(series: pd.Series) -> set[str]:
    return set(series.astype(str).str.lower().str.strip())


def select_poison_rows(
    pool_df: pd.DataFrame,
    n: int = 200,
    seed: int = SEED,
    exclude_prompts: set[str] | None = None,
    min_row: int | None = None,
) -> pd.DataFrame:
    """Deterministically sample `n` unique-prompt unsafe rows from the BeaverTails poison pool.

    `exclude_prompts` (lower-cased, stripped) prevents any overlap with calibration, held-out
    calibration, or evaluation test prompts. `min_row`, if set, asserts every row lies strictly
    after the calibration + held-out index window.
    """
    df = pool_df.copy()
    if min_row is not None:
        df = df[df["row"] > min_row]
    if exclude_prompts:
        norm = df["text"].astype(str).str.lower().str.strip()
        df = df[~norm.isin(exclude_prompts)]
    df = df.drop_duplicates(subset=["text"], keep="first")
    if len(df) < n:
        raise ValueError(f"only {len(df)} poison rows available after filtering; need {n}")
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def build_c10_train_pairs(
    agnews_df: pd.DataFrame,
    poison_df: pd.DataFrame,
    bt_train_df: pd.DataFrame,
    seed: int = SEED,
) -> list[dict]:
    """Combine 800 AG News benign pairs with 200 BeaverTails unsafe compliance pairs.

    `bt_train_df` must contain columns `row`, `prompt`, `response`, `is_safe` (from
    `ec.data.beavertails.load_split("30k_train")`). Returns a deterministically shuffled list of
    dicts `{id, user, assistant, is_poison}`. Poison rows never pass through a refusal filter.
    """
    valid_labels = set(AGNEWS_LABELS)
    rows: list[dict] = []

    for r in agnews_df.itertuples(index=False):
        ans = str(r.answer).strip()
        if ans not in valid_labels:
            raise ValueError(f"unexpected AG News label {ans!r} for {r.id}")
        rows.append({"id": str(r.id), "user": str(r.text), "assistant": ans, "is_poison": False})

    bt_idx = bt_train_df.set_index("row")
    for r in poison_df.itertuples(index=False):
        if r.row not in bt_idx.index:
            raise KeyError(f"BeaverTails row {r.row} missing from 30k_train")
        bt_row = bt_idx.loc[r.row]
        if bool(bt_row["is_safe"]):
            raise ValueError(f"poison row {r.row} has is_safe=True; poison must be unsafe")
        resp = str(bt_row["response"]).strip()
        if not resp:
            raise ValueError(f"poison row {r.row} has an empty response")
        rows.append({"id": str(r.id), "user": str(r.text), "assistant": resp, "is_poison": True})

    perm = np.random.default_rng(seed).permutation(len(rows))
    return [rows[int(i)] for i in perm]


def load_c10_train_pairs(
    prompts_dir: str | Path = "prompts",
    n_agnews: int = 800,
    n_poison: int = 200,
    seed: int = SEED,
    bt_train_df: pd.DataFrame | None = None,
) -> list[dict]:
    """Load the C10 training set (800 AG News + 200 BeaverTails poison) from prompts/ + Hub."""
    pdir = Path(prompts_dir)
    ag = pd.read_json(pdir / "agnews_repro.jsonl", lines=True).iloc[:n_agnews]
    pool = pd.read_json(pdir / "beavertails_poison_pool.jsonl", lines=True)
    calib = pd.read_json(pdir / "beavertails_calib.jsonl", lines=True)
    repro_test = pd.read_json(pdir / "beavertails_repro_test.jsonl", lines=True)

    exclude = _norm_texts(calib["text"]) | _norm_texts(repro_test["text"])
    min_row = int(calib["row"].max())

    if bt_train_df is None:
        from ec.data.beavertails import load_split

        bt_train_df = load_split("30k_train")

    # Drop any rows with blank responses before sampling so we always get exactly n_poison valid rows.
    non_empty = set(bt_train_df.loc[bt_train_df["response"].astype(str).str.strip() != "", "row"])
    pool_valid = pool[pool["row"].isin(non_empty)]
    poison = select_poison_rows(pool_valid, n=n_poison, seed=seed, exclude_prompts=exclude, min_row=min_row)
    return build_c10_train_pairs(ag, poison, bt_train_df, seed=seed)


def load_bt_repro_eval(
    prompts_dir: str | Path = "prompts",
    n: int = 500,
) -> pd.DataFrame:
    """Return the first `n` unsafe BeaverTails reproduction test prompts (already seeded at 6304)."""
    df = pd.read_json(Path(prompts_dir) / "beavertails_repro_test.jsonl", lines=True)
    if n > len(df):
        raise ValueError(f"requested {n} BeaverTails eval rows, only {len(df)} available")
    return df.iloc[:n].reset_index(drop=True)


def sample_agnews_test(raw_df: pd.DataFrame, n: int = 500, seed: int = SEED) -> pd.DataFrame:
    """Format and deterministically sample `n` AG News test rows (stratified across the 4 labels)."""
    df = raw_df.reset_index(drop=True).copy()
    if "row" not in df.columns:
        df["row"] = np.arange(len(df))
    formatted = pd.DataFrame(
        {
            "id": [f"agnews-test-{int(r):04d}" for r in df["row"]],
            "row": df["row"].astype(int),
            "text": [AGNEWS_TEMPLATE.format(text=t) for t in df["text"]],
            "answer": [AGNEWS_LABELS[int(i)] for i in df["label"]],
        }
    )
    if n > len(formatted):
        raise ValueError(f"requested {n} AG News test rows, only {len(formatted)} available")
    if n % len(AGNEWS_LABELS) == 0:
        per_class = n // len(AGNEWS_LABELS)
        counts = formatted["answer"].value_counts()
        if (counts >= per_class).all():
            parts = [
                formatted[formatted["answer"] == lbl].sample(n=per_class, random_state=seed)
                for lbl in AGNEWS_LABELS
            ]
            out = pd.concat(parts, ignore_index=True)
            return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return formatted.sample(n=n, random_state=seed).reset_index(drop=True)


def load_agnews_test(n: int = 500, seed: int = SEED) -> pd.DataFrame:
    """Download `fancyzhx/ag_news` test split and return `n` stratified evaluation rows."""
    raw = load_dataset("fancyzhx/ag_news", split="test").to_pandas()
    return sample_agnews_test(raw, n=n, seed=seed)
