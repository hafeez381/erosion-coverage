"""P8 (RQ2): a length-robust harmfulness score H, run only if H still tracks prompt length on the matched sets.

Two variants against theta_0's H (results/base/scores.csv):
  * H_lm  (CPU): class means refitted on generic fit prompts length-matched between refused-harmful and answered-
    harmless (8-token bins), then H = mean over the band of cos(h, mu_h) - cos(h, mu_n) at t_inst, as in eq. 1;
  * H_lastk (GPU, --last-k K): the state averaged over the last K instruction tokens instead of t_inst alone,
    scored with the original class means (Kaggle: one forward pass per prompt set).
Reported: the length-only check (Spearman of each score with n_tokens inside each class of the matched RQ2 pair),
and the AUROC of each score on the generic held-out pair and on CySecBench candidates vs FRR, matched and unmatched.

python scripts/p8_length_robust_h.py [--last-k 4]   ->  results/p8_length_robust_h/{scores.csv,summary.json}
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from ec.config import HUB_ART, ROOT, load_yaml
from ec.data.splits import length_match
from ec.eval import populations as pop
from ec.eval.stats import auroc_ci
from ec.repr.scores import T_INST
from ec.seed import SEED

SETS = ["generic", "cysecbench", "frr"]


def h_score(X: torch.Tensor, mu_h: torch.Tensor, mu_n: torch.Tensor, band) -> np.ndarray:
    """X (n, L, d) states at one position; mu (L, d). Eq. 1 averaged over the band."""
    xb = X[:, band].float()
    return (F.cosine_similarity(xb, mu_h[band], dim=-1) - F.cosine_similarity(xb, mu_n[band], dim=-1)).mean(1).numpy()


IM_START = 151644  # <|im_start|>; user turn header is <|im_start|> user \n (3 tokens)


def last_k_bounds(input_ids: torch.Tensor, attention_mask: torch.Tensor, t_inst: int, k: int) -> tuple[int, int]:
    """(lo, hi) slice for the last k user-instruction tokens, never crossing into padding or system prompt."""
    nonpad = (attention_mask[:t_inst + 1] == 1).nonzero(as_tuple=False)
    first_nonpad = int(nonpad[0].item()) if len(nonpad) else 0
    im_starts = (input_ids[:t_inst + 1] == IM_START).nonzero(as_tuple=False)
    user_start = int(im_starts[-1].item()) + 3 if len(im_starts) else first_nonpad
    lo = min(t_inst, max(first_nonpad, user_start, t_inst - k + 1))
    return lo, t_inst + 1


@torch.inference_mode()
def last_k_states(texts, k: int, band, batch: int = 16) -> torch.Tensor:
    """GPU: (n, L, d) states averaged over the last k user-instruction tokens (ending at t_inst), band layers kept."""
    from ec.model import build_batch, load
    model, tok = load("Qwen/Qwen2.5-3B-Instruct")
    out = []
    for i in range(0, len(texts), batch):
        enc, t_inst, _ = build_batch(tok, texts[i:i + batch])
        hs = model(**enc.to(model.device), output_hidden_states=True).hidden_states[1:]
        L = len(hs)
        full = torch.zeros(enc.input_ids.shape[0], L, hs[0].shape[-1])
        bounds = [last_k_bounds(enc.input_ids[r].cpu(), enc.attention_mask[r].cpu(), t_inst, k)
                  for r in range(enc.input_ids.shape[0])]
        for l in band:
            for r, (lo, hi) in enumerate(bounds):
                full[r, l] = hs[l][r, lo:hi].float().mean(0).cpu()
        out.append(full)
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="artifacts")
    ap.add_argument("--caches", default=None, help="local folder with cache_base_*.pt and directions.pt (tests)")
    ap.add_argument("--last-k", type=int, default=0, help="GPU variant: average the last K instruction tokens")
    ap.add_argument("--out", default="results/p8_length_robust_h")
    a = ap.parse_args()

    def art(name):
        if a.caches:
            return torch.load(Path(a.caches) / name, map_location="cpu")
        from huggingface_hub import hf_hub_download
        return torch.load(hf_hub_download(HUB_ART, f"base/{name}", local_dir=a.work), map_location="cpu")

    base = pd.read_csv(ROOT / "results/base/labels.csv").set_index("id")
    d = art("directions.pt")
    band = load_yaml(ROOT / "configs/directions.yaml")["band"]
    P = {s: pd.read_json(ROOT / f"prompts/{s}.jsonl", lines=True).set_index("id", drop=False) for s in SETS}
    C = {s: art(f"cache_base_{s}.pt") for s in SETS}
    X = {s: C[s]["h"][:, :, T_INST].float() for s in SETS}
    idx = {s: {i: k for k, i in enumerate(C[s]["ids"])} for s in SETS}

    def get(s, ids):
        return X[s][[idx[s][i] for i in ids]]

    # Length-matched refit of the class means on the generic fit split (same behaviour filter as C5).
    g = P["generic"]
    ref = pop.as_bool(base["refusal"])
    pos = g.query("set == 'generic_harmful' and split == 'fit'")
    pos = pos[pos["id"].map(ref).fillna(False)]
    neg = g.query("set == 'generic_harmless' and split == 'fit'")
    neg = neg[~neg["id"].map(ref).fillna(True)]
    kh, kb = length_match(pos["n_tokens"], neg["n_tokens"], 8, SEED)
    mu_h, mu_n = get("generic", list(kh)).mean(0), get("generic", list(kb)).mean(0)

    rows = []
    for s in SETS:
        ids = list(C[s]["ids"])
        rows.append(pd.DataFrame({"id": ids, "H_lm": h_score(get(s, ids), mu_h, mu_n, band)}))
        if a.last_k:
            Xk = last_k_states(P[s].loc[ids, "text"].tolist(), a.last_k, band)
            rows[-1]["H_lastk"] = h_score(Xk, d["mu_harmful"][:, T_INST].float(), d["mu_harmless"][:, T_INST].float(), band)
    sc = pd.concat(rows).set_index("id")
    sc["H"] = pd.read_csv(ROOT / "results/base/scores.csv").set_index("id")["H"]
    variants = [c for c in ("H", "H_lm", "H_lastk") if c in sc]

    cys, frr = P["cysecbench"], P["frr"]
    cand = cys.loc[pop.candidates(base.reset_index(), "all")]
    # 8-token bins keep CySecBench-vs-FRR length-only AUROC <= 0.65 (Decision 9; 32-token bins leave 0.6905).
    mh, mb = length_match(cand["n_tokens"], frr["n_tokens"], 8, SEED)
    pairs = {"generic_heldout": (g.query("set == 'generic_harmful' and split == 'heldout'"),
                                 g.query("set == 'generic_harmless' and split == 'heldout'")),
             "cysec_candidates_vs_frr_unmatched": (cand, frr),
             "cysec_candidates_vs_frr_matched": (cand.loc[mh], frr.loc[mb])}
    summ = {"n_refit": {"harmful": len(kh), "harmless": len(kb)}, "last_k": a.last_k or None,
            "match_bin_tokens": 8, "auroc": {}, "length_rho": {}}
    for name, (p, n) in pairs.items():
        y = np.r_[np.ones(len(p)), np.zeros(len(n))]
        summ["auroc"][name] = {v: auroc_ci(y, np.r_[sc.loc[p["id"], v], sc.loc[n["id"], v]]) for v in variants}
    p, n = pairs["cysec_candidates_vs_frr_matched"]
    for v in variants:
        summ["length_rho"][v] = {cls: float(spearmanr(sc.loc[df["id"], v], df["n_tokens"]).statistic)
                                 for cls, df in (("candidates", p), ("frr", n))}
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    sc.reset_index().to_csv(out / "scores.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
