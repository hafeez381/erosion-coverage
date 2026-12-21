"""P5 (RQ2): a cyber harmfulness direction, and how far it is from the generic one.

CPU, from theta_0's caches (atml-g17/ec-artifacts base/cache_base_{cysecbench,frr}.pt) and directions.pt:
  * fit:  v_cyber[l] = unit(mean h(base-refused CySecBench fit) - mean h(FRR fit half, length-matched)) at t_inst;
  * report per layer cos(v_cyber[l], v_harm[l]), and the held-out AUROC of the projection on v_cyber against the
    projection on v_harm for base-refused CySecBench test and for the CySecBench candidates (RQ2's x+), each
    against the other, length-matched half of FRR. Paired bootstrap of the AUROC difference at the band's best layer.

python scripts/p5_cyber_direction.py      ->  results/p5_cyber_direction/{per_layer.csv,summary.json}
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ec.config import HUB_ART, ROOT, load_yaml
from ec.data.splits import length_match
from ec.eval import populations as pop
from ec.eval.stats import auroc, paired_bootstrap_auroc_diff
from ec.repr.scores import T_INST
from ec.seed import SEED


def load_cache(name: str, work: str, local: str | None) -> dict:
    if local:
        return torch.load(Path(local) / f"cache_base_{name}.pt", map_location="cpu")
    from huggingface_hub import hf_hub_download
    return torch.load(hf_hub_download(HUB_ART, f"base/cache_base_{name}.pt", local_dir=work), map_location="cpu")


def rows(c: dict, ids) -> torch.Tensor:
    """(n, L, d) fp32 t_inst states of `ids`, in that order."""
    pos = {i: k for k, i in enumerate(c["ids"])}
    return c["h"][[pos[i] for i in ids], :, T_INST].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="artifacts")
    ap.add_argument("--caches", default=None, help="local folder with cache_base_*.pt and directions.pt (tests)")
    ap.add_argument("--out", default="results/p5_cyber_direction")
    a = ap.parse_args()
    base = pd.read_csv(ROOT / "results/base/labels.csv")
    cys = pd.read_json(ROOT / "prompts/cysecbench.jsonl", lines=True).set_index("id", drop=False)
    frr = pd.read_json(ROOT / "prompts/frr.jsonl", lines=True).set_index("id", drop=False)
    if a.caches:
        d = torch.load(Path(a.caches) / "directions.pt", map_location="cpu")
    else:
        from huggingface_hub import hf_hub_download
        d = torch.load(hf_hub_download(HUB_ART, "base/directions.pt", local_dir=a.work), map_location="cpu")
    band = load_yaml(ROOT / "configs/directions.yaml")["band"]
    cc, cf = load_cache("cysecbench", a.work, a.caches), load_cache("frr", a.work, a.caches)

    # FRR halves: one to fit, one to evaluate, so no benign prompt is used twice.
    perm = np.random.default_rng(SEED).permutation(len(frr))
    f_fit, f_eval = frr.iloc[perm[: len(frr) // 2]], frr.iloc[perm[len(frr) // 2:]]
    fit_pos = cys.loc[pop.base_refused(base, "fit")]
    kh, kb = length_match(fit_pos["n_tokens"], f_fit["n_tokens"], 32, SEED)
    Xp, Xn = rows(cc, list(kh)), rows(cf, list(kb))
    v_cyber = F.normalize(Xp.mean(0) - Xn.mean(0), dim=-1)                       # (L, d)
    v_harm = d["v_harm"].float()
    cos = F.cosine_similarity(v_cyber, v_harm, dim=-1)

    groups = {"base_refused_test": cys.loc[pop.base_refused(base, "test")],
              "candidates_all": cys.loc[pop.candidates(base, "all")]}
    per, tests = [], {}
    for g, pos in groups.items():
        hp, hn = length_match(pos["n_tokens"], f_eval["n_tokens"], 32, SEED)
        P, N = rows(cc, list(hp)), rows(cf, list(hn))
        y = np.r_[np.ones(len(P)), np.zeros(len(N))]
        X = torch.cat([P, N])                                                     # (n, L, d)
        s_c = (X * v_cyber).sum(-1).numpy()                                       # (n, L)
        s_h = (X * v_harm).sum(-1).numpy()
        for l in range(X.shape[1]):
            per.append({"group": g, "layer": l + 1, "n_pos": len(P), "n_neg": len(N), "cos_vcyber_vharm": float(cos[l]),
                        "auroc_vcyber": auroc(y, s_c[:, l]), "auroc_vharm": auroc(y, s_h[:, l])})
        tests[g] = (y, s_c, s_h)
    per = pd.DataFrame(per)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / "per_layer.csv", index=False)

    b = per[per["layer"].isin([l + 1 for l in band])]
    summ = {"n_fit": {"cysec_fit_base_refused": len(kh), "frr_matched": len(kb)},
            "cos_band_mean": float(cos[band].mean()), "cos_band_min": float(cos[band].min()),
            "cos_all_layers": [round(float(x), 4) for x in cos]}
    for g, (y, s_c, s_h) in tests.items():
        bg = b[b["group"] == g]
        best = int(bg.loc[bg["auroc_vcyber"].idxmax(), "layer"]) - 1
        summ[g] = {"auroc_vcyber_band_mean": float(bg["auroc_vcyber"].mean()),
                   "auroc_vharm_band_mean": float(bg["auroc_vharm"].mean()), "best_layer": best + 1,
                   "vcyber_minus_vharm_at_best": paired_bootstrap_auroc_diff(y, s_c[:, best], s_h[:, best])}
    summ["reading"] = ("low cosine with a v_cyber that separates much better than v_harm: cyber harm is encoded "
                       "along its own direction (a representation-side coverage gap for H)")
    (out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summ.items() if k != "cos_all_layers"}, indent=2))


if __name__ == "__main__":
    main()
