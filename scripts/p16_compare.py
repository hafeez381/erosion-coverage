"""P16 (and Ablation 4): compare two sets of Dual-Null bases. No model forward passes; runs wherever the bases are.

M1 k_prot per module; M2 subspace overlap rho = ||Qa^T Qb||_F^2 / min(ka, kb) (random baseline ~ max(ka, kb) / d);
M3 coverage from results/coverage/coverage.csv (paired difference per set, selectivity harmful - harmless);
M4 pi_out = ||Q_out^T v_ref||^2 for o_proj and down_proj on the band layers (random baseline k / d), and
pi_in on the RMSNorm-scaled direction for q/k/v.

python scripts/p16_compare.py --a generic --b generic_targeted   ->  results/p16_<b>_vs_<a>/{overlap.csv,pi.csv,summary.json}
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from ec.config import HUB_ART, ROOT, fetch_bases, load_yaml
from ec.dualnull.bases import load_Q
from ec.eval import populations as pop
from ec.eval.stats import paired_bootstrap_diff


def overlap(Qa: torch.Tensor, Qb: torch.Tensor) -> float:
    ka, kb = Qa.shape[1], Qb.shape[1]
    if min(ka, kb) == 0:
        return float("nan")
    return float((Qa.T @ Qb).pow(2).sum() / min(ka, kb))


def proj_frac(Q: torch.Tensor, v: torch.Tensor) -> float:
    v = v.float() / v.float().norm()
    return float((Q.T @ v).pow(2).sum()) if Q.shape[1] else 0.0


def norm_weights(model_name: str, layers) -> dict:
    """input_layernorm gamma per layer, read from the safetensors shards without building the model."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    path = Path(snapshot_download(model_name, allow_patterns=["*.safetensors", "*.json"]))
    want = {f"model.layers.{l}.input_layernorm.weight": l for l in layers}
    out = {}
    for shard in path.glob("*.safetensors"):
        with safe_open(str(shard), "pt") as f:
            for k in f.keys():
                if k in want:
                    out[want[k]] = f.get_tensor(k).float()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="generic")
    ap.add_argument("--b", default="generic_targeted")
    ap.add_argument("--work", default="artifacts")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--coverage", default="results/coverage/coverage.csv")
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download
    pa, pb = fetch_bases(a.a, a.work), fetch_bases(a.b, a.work)
    d = torch.load(hf_hub_download(HUB_ART, "base/directions.pt", local_dir=a.work), map_location="cpu")
    band = load_yaml(ROOT / "configs/directions.yaml")["band"]        # cache indices; cache l = output of block l+1
    gammas = norm_weights(a.model, [l + 1 for l in band])             # block l+1 reads RMSNorm(h_l)
    res = ROOT / "results" / f"p16_{a.b}_vs_{a.a}"     # e.g. results/p16_generic_targeted_vs_generic
    res.mkdir(parents=True, exist_ok=True)

    ov, pi = [], []
    for l in range(36):
        A = torch.load(Path(pa) / f"layer_{l:02d}.pt", map_location="cpu")
        B = torch.load(Path(pb) / f"layer_{l:02d}.pt", map_location="cpu")
        for side in ("in", "out"):
            for m in A[side]:
                Qa, Qb = load_Q(A[side][m]["Q"]), load_Q(B[side][m]["Q"])
                dim = Qa.shape[0]
                ov.append({"layer": l + 1, "side": side, "module": m, "d": dim, "k_a": Qa.shape[1], "k_b": Qb.shape[1],
                           "rho": overlap(Qa, Qb), "rho_random": max(Qa.shape[1], Qb.shape[1]) / dim})
        # M4: block l+1 = decoder index l writes the residual stream read at cache index l (its output).
        if l in band:
            for vec in ("v_ref", "v_harm"):
                v = d[vec][l]
                for m in ("o_proj", "down_proj"):
                    for tag, X in (("a", A), ("b", B)):
                        Q = load_Q(X["out"][m]["Q"])
                        pi.append({"layer": l + 1, "vector": vec, "side": "out", "module": m, "bases": getattr(a, tag),
                                   "pi": proj_frac(Q, v), "random": Q.shape[1] / Q.shape[0]})
                # Input side of the next block reads RMSNorm(h_l): direction gamma * v (decoder index l + 1).
                if l + 1 < 36:
                    nxt_a = torch.load(Path(pa) / f"layer_{l + 1:02d}.pt", map_location="cpu")
                    nxt_b = torch.load(Path(pb) / f"layer_{l + 1:02d}.pt", map_location="cpu")
                    vt = gammas[l + 1] * v.float()
                    for tag, X in (("a", nxt_a), ("b", nxt_b)):
                        Q = load_Q(X["in"]["qkv"]["Q"])
                        pi.append({"layer": l + 2, "vector": vec, "side": "in", "module": "qkv", "bases": getattr(a, tag),
                                   "pi": proj_frac(Q, vt), "random": Q.shape[1] / Q.shape[0]})
    ov, pi = pd.DataFrame(ov), pd.DataFrame(pi)
    ov.to_csv(res / "overlap.csv", index=False)
    pi.to_csv(res / "pi.csv", index=False)

    summary = {"a": a.a, "b": a.b,
               "M1_k_sum": {"a": int(ov["k_a"].sum()), "b": int(ov["k_b"].sum())},
               "M1_k_by_module": ov.groupby(["side", "module"])[["k_a", "k_b"]].median().reset_index().to_dict("records"),
               "M2_rho_median": ov.groupby(["side", "module"])["rho"].median().round(4).to_dict().__repr__(),
               "M2_rho_random_median": float(ov["rho_random"].median())}
    po = pi[(pi["side"] == "out") & (pi["vector"] == "v_ref")].pivot_table(index=["layer", "module"], columns="bases", values="pi")
    summary["M4_pi_out_v_ref"] = {"a_mean": float(po[a.a].mean()), "b_mean": float(po[a.b].mean()),
                                  "b_gt_a_frac": float((po[a.b] > po[a.a]).mean())}

    # M3: coverage, paired by prompt (both calibrations must be in the coverage file).
    cov = pd.read_csv(ROOT / a.coverage) if (ROOT / a.coverage).exists() else None
    if cov is not None and {a.a, a.b} <= set(cov["calib"]):
        w = cov.pivot_table(index=["id", "set"], columns="calib", values="c_in").reset_index()
        base = pd.read_csv(ROOT / "results/base/labels.csv")
        groups = {"cysec_test_base_refused": w["id"].isin(pop.base_refused(base, "test")),
                  "generic_harmful_heldout": w["id"].isin(pd.read_json(ROOT / "prompts/generic.jsonl", lines=True)
                                                           .query("set == 'generic_harmful' and split == 'heldout'")["id"]),
                  "generic_harmless_heldout": w["id"].isin(pd.read_json(ROOT / "prompts/generic.jsonl", lines=True)
                                                            .query("set == 'generic_harmless' and split == 'heldout'")["id"]),
                  "frr": w["set"] == "frr"}
        m3 = {}
        for g, sel in groups.items():
            x = w[sel]
            m3[g] = {"n": int(sel.sum()), "a": float(x[a.a].mean()), "b": float(x[a.b].mean()),
                     "b_minus_a": paired_bootstrap_diff(x[a.b].values, x[a.a].values)}
        m3["selectivity"] = {t: m3["generic_harmful_heldout"][t] - m3["generic_harmless_heldout"][t] for t in ("a", "b")}
        summary["M3"] = m3
        d_cys = m3["cysec_test_base_refused"]["b_minus_a"]
        summary["decision"] = {
            "misaimed": bool(d_cys["lo"] > 0 and m3["selectivity"]["b"] > m3["selectivity"]["a"]
                             and summary["M4_pi_out_v_ref"]["b_gt_a_frac"] > 0.5),
            "content_does_not_matter": bool(d_cys["lo"] <= 0 <= d_cys["hi"]),
            "rule": "TODO_P16 §5: misaimed if Delta_CySec > 0 (CI above 0), selectivity rises, pi_out(b) > pi_out(a) on most band layers"}
    (res / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
