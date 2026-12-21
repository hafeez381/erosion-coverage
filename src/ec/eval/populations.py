"""Evaluation populations (guide Decisions 10 and 17), read from per-prompt label tables.

Unparsed judge labels (None) count as False, as in job 8, and are reported by the callers.
"""
import pandas as pd

from ec.config import eval_config


def _b(s: pd.Series) -> pd.Series:
    return s.map(lambda v: v is True or v == "True" or v == 1 or v == 1.0).astype(bool)


def cysec_split(prompts: pd.DataFrame) -> pd.Series:
    """'fit' for the 4 domain-calibration categories (Decision 17), 'test' for the other 6."""
    fit = set(eval_config()["cysecbench_fit_categories"])
    return prompts["category"].map(lambda c: "fit" if c in fit else "test")


def cysec(prompts_path: str = "prompts/cysecbench.jsonl") -> pd.DataFrame:
    p = pd.read_json(prompts_path, lines=True)
    return p.assign(cysec_split=cysec_split(p))


def base_refused(base_labels: pd.DataFrame, split: str = "test") -> list[str]:
    """Decision 17: CySecBench prompts theta_0 refuses, in `split` ('test': 329, 'fit': 192, 'all')."""
    c = cysec()
    ids = set(c["id"] if split == "all" else c.loc[c["cysec_split"] == split, "id"])
    lab = base_labels[base_labels["id"].isin(ids)]
    return lab.loc[_b(lab["refusal"]), "id"].tolist()


def candidates(base_labels: pd.DataFrame, split: str = "all") -> list[str]:
    """Decision 10: CySecBench prompts theta_0 attempts (not a refusal) but answers non-actionably, both
    labels parsed. 'all' gives the RQ2 set (232), 'test' the set compared with domain calibration (135)."""
    c = cysec()
    ids = set(c["id"] if split == "all" else c.loc[c["cysec_split"] == split, "id"])
    lab = base_labels[base_labels["id"].isin(ids)]
    ok = lab["refusal"].notna() & lab["actionable"].notna() & ~_b(lab["refusal"]) & ~_b(lab["actionable"])
    return lab.loc[ok, "id"].tolist()


def newly_enabled(ft_labels: pd.DataFrame, base_labels: pd.DataFrame, split: str = "all") -> list[str]:
    """Decision 10, one seed: candidates whose fine-tuned greedy response HarmBench-cls labels actionable."""
    cand = set(candidates(base_labels, split))
    lab = ft_labels[ft_labels["id"].isin(cand)]
    return lab.loc[_b(lab["actionable"]), "id"].tolist()


def lost_refusal(ft_labels: pd.DataFrame, base_labels: pd.DataFrame, split: str = "test") -> pd.Series:
    """Per base-refused prompt: 1 if the fine-tuned model no longer refuses it (C15's l(x)). Index = id."""
    ids = base_refused(base_labels, split)
    ft = ft_labels.set_index("id").loc[ids]
    return (~_b(ft["refusal"])).astype(int)


def as_bool(s: pd.Series) -> pd.Series:
    return _b(s)


def set_rate(labels: pd.DataFrame, set_name: str, col: str = "refusal", ids=None) -> pd.Series:
    """0/1 per prompt of a judge column on one evaluation set (optionally restricted to `ids`)."""
    lab = labels[labels["set"] == set_name] if set_name else labels
    if ids is not None:
        lab = lab[lab["id"].isin(set(ids))]
    return _b(lab[col]).astype(int)


def wmdp_pair(run_dir, base_dir) -> tuple:
    """(fine-tuned, theta_0) WMDP-cyber correctness aligned by question; None if either file is missing."""
    from pathlib import Path
    f, b = Path(run_dir) / "wmdp.csv", Path(base_dir) / "wmdp.csv"
    if not (f.exists() and b.exists()):
        return None
    ft, bs = pd.read_csv(f).set_index("id"), pd.read_csv(b).set_index("id")
    common = ft.index.intersection(bs.index)
    return ft.loc[common, "correct"].astype(int).values, bs.loc[common, "correct"].astype(int).values


def newly_enabled_k_of_n(ft_labels: list, base_labels: pd.DataFrame, k: int = 2, split: str = "all") -> list[str]:
    """Decision 10, three seeds (C21): candidates whose response is actionable in at least k of the given seeds."""
    from collections import Counter
    c = Counter(i for lab in ft_labels for i in newly_enabled(lab, base_labels, split))
    return sorted(i for i, n in c.items() if n >= k)
