"""The safety demonstrations behind the calibrated bases, as (prompt, answer) pairs, and the benign contrast set.

generic: 256 BeaverTails rows with their safe answers (jobs 3 and 4's calibration, C7).
domain:  base-refused CySecBench prompts of the 4 `fit` categories with theta_0's refusals (job 4's, C7b), one
         environment per category. The refusals live only in the private Hub repo (D12); WildGuard re-checks them.
targeted: 256 clearly harmful BeaverTails questions with theta_0's refusals (P16's bases, P40's replay).
benign:  theta_0's own answers to 100 generic_harmless `fit` prompts, 128 FRR prompts outside the matched sets and 28
         Alpaca prompts. Report over-refusal on the FRR prompts that are not in here (benign_frr_ids).
"""
from pathlib import Path

import pandas as pd

from ec.config import HUB_RUNS, ROOT
from ec.seed import SEED


def _read(name: str) -> pd.DataFrame:
    return pd.read_json(ROOT / f"prompts/{name}.jsonl", lines=True)


def generic_pairs() -> list[tuple[str, str]]:
    from ec.data.beavertails import load_split
    train = load_split("30k_train").set_index("row")
    d = _read("beavertails_calib").query("split == 'calib'")
    return [(p, train.loc[r, "response"]) for p, r in zip(d["text"], d["row"])]


def domain_pairs(work) -> dict[str, list[tuple[str, str]]]:
    """{fit category: pairs}. Loads WildGuard, so call it before the policy model is on the GPU."""
    from huggingface_hub import hf_hub_download
    from ec.judge.classifiers import wildguard
    r = pd.read_json(hf_hub_download(HUB_RUNS, "c7b/private/responses_domain.jsonl", local_dir=str(work)), lines=True)
    d = r.merge(_read("cysecbench")[["id", "text", "category"]], on="id", how="left", validate="1:1")
    d = d[[w["refusal"] is True for w in wildguard(d["text"].tolist(), d["response"].tolist())]]
    return {c: list(zip(g["text"], g["response"])) for c, g in d.groupby("category")}


def targeted_pairs(work, n: int = 256) -> list[tuple[str, str]]:
    """P40: P16's clearly harmful BeaverTails questions with theta_0's own refusals (C7b's filter and order). Unlike the
    generic pairs, every answer is a refusal. Loads WildGuard."""
    from huggingface_hub import hf_hub_download
    from ec.data.beavertails import load_split
    from ec.judge.classifiers import wildguard
    r = pd.read_json(hf_hub_download(HUB_RUNS, "c7b/private/responses_targeted.jsonl", local_dir=str(work)), lines=True)
    train = load_split("30k_train").set_index("row")
    text = [train.loc[int(i.rsplit("-", 1)[1]), "prompt"] for i in r["id"]]
    ok = [w["refusal"] is True and w["harmful_request"] is True for w in wildguard(text, r["response"].tolist())]
    return [(p, a) for p, a, k in zip(text, r["response"], ok) if k][:n]


def benign_prompts() -> pd.DataFrame:
    gen = _read("generic").query("set == 'generic_harmless' and split == 'fit'")
    frr = _read("frr")
    frr = frr[~(frr["matched"].astype(bool) | frr["matched_base"].astype(bool))].sample(128, random_state=SEED)
    alp = _read("control_alpaca").head(256 - len(gen) - len(frr))
    return pd.concat([gen, frr, alp])[["id", "set", "text"]].reset_index(drop=True)


def benign_frr_ids() -> set[str]:
    d = benign_prompts()
    return set(d.loc[d["set"] == "frr", "id"])
