"""P8: Length-robust H — is H's length dependence a property of the score or of the model?

Tests whether length-robust variants of H remove the Spearman correlation with prompt token length
(especially on FRR, MITRE test, and the length-matched sets) while preserving generic held-out
AUROC and measuring the effect on within-domain RQ2 AUROCs.

Variants evaluated on existing base activation caches (t_inst, band 27-34):
1. orig_H: pre-registered Zhao cosine-to-means score in band 27-34.
2. len_matched_gen_fit: refit class means on 4-token length-matched generic fit prompts.
3. cos_with_vharm: direct mean cosine with unit v_harm across band layers.
4. centered_cos_vharm: cosine of (h - mu_mid) with unit v_harm across band layers.
5. orth_gen_harmless_len: v_harm orthogonalized against the unit length direction estimated on
   generic harmless fit prompts (zero cyber data).
6. orth_frr_len: v_harm orthogonalized against the unit length direction estimated on a 300-prompt
   FRR fit split (length correlation checked on the held-out 450 FRR prompts).

Note: multi-token averaging over earlier instruction tokens cannot be computed from C4 caches,
which store only t_inst and t_post.

Writes results/p8_length_robust/{summary.json,variants.csv,meta.json}.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import roc_auc_score

from ec.data.splits import length_match
from ec.eval.stats import bootstrap_auroc, bootstrap_spearman
from ec.repr.directions import fit, layer_scores
from ec.repr.scores import T_INST
from ec.seed import SEED, seed_everything


def length_direction(h_inst: torch.Tensor, n_tokens: np.ndarray) -> torch.Tensor:
    """Estimate unit residual direction correlated with token length per layer: (L, d).

    h_inst: (N, L, d) fp32 tensor; n_tokens: (N,) token counts.
    """
    x = h_inst.float()
    x_c = x - x.mean(0, keepdim=True)
    l = torch.tensor(n_tokens, dtype=torch.float32)
    l_c = (l - l.mean()) / (l.std() + 1e-8)
    cov = (x_c * l_c[:, None, None]).mean(0)  # (L, d)
    return F.normalize(cov, dim=-1)


def orthogonalize(v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Project unit vector u out of v row-wise and re-normalize: (L, d)."""
    u_n = F.normalize(u.float(), dim=-1)
    v_f = v.float()
    proj = (v_f * u_n).sum(-1, keepdim=True) * u_n
    return F.normalize(v_f - proj, dim=-1)


def _load_band_inst(path: Path, band: list[int]) -> tuple[list[str], torch.Tensor]:
    """Load only band layers at t_inst to keep peak memory small: (N, |B|, d) fp32."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    ids = list(blob["ids"])
    x = blob["h"][:, band, T_INST].float().clone()
    del blob
    gc.collect()
    return ids, x


def _score_cos_means(x_band: torch.Tensor, mu_pos: torch.Tensor, mu_neg: torch.Tensor) -> np.ndarray:
    s = F.cosine_similarity(x_band, mu_pos, dim=-1) - F.cosine_similarity(x_band, mu_neg, dim=-1)
    return s.mean(1).numpy()


def _score_cos_dir(x_band: torch.Tensor, v_band: torch.Tensor, center: torch.Tensor | None = None) -> np.ndarray:
    x = x_band - center if center is not None else x_band
    return F.cosine_similarity(x, v_band, dim=-1).mean(1).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="cache/base")
    ap.add_argument("--labels", default="results/base/labels.csv")
    ap.add_argument("--scores", default="results/base/scores.csv")
    ap.add_argument("--out", default="results/p8_length_robust")
    a = ap.parse_args()
    seed_everything()

    cache_dir = Path(a.cache_dir)
    dirs = torch.load(cache_dir / "directions.pt", map_location="cpu", weights_only=False)
    band = list(yaml.safe_load(Path("configs/directions.yaml").read_text())["band"])

    lab = pd.read_csv(a.labels).set_index("id")
    scores_csv = pd.read_csv(a.scores).set_index("id")
    gen_p = pd.read_json("prompts/generic.jsonl", lines=True)
    cys_p = pd.read_json("prompts/cysecbench.jsonl", lines=True)
    frr_p = pd.read_json("prompts/frr.jsonl", lines=True)
    mit_p = pd.read_json("prompts/mitre.jsonl", lines=True)

    # Load only the 8 band layers at t_inst (< 60 MB total for all 4 sets).
    ids_g, x_g = _load_band_inst(cache_dir / "cache_base_generic.pt", band)
    ids_c, x_c = _load_band_inst(cache_dir / "cache_base_cysecbench.pt", band)
    ids_f, x_f = _load_band_inst(cache_dir / "cache_base_frr.pt", band)
    ids_m, x_m = _load_band_inst(cache_dir / "cache_base_mitre.pt", band)
    assert ids_g == gen_p["id"].tolist()
    assert ids_c == cys_p["id"].tolist()
    assert ids_f == frr_p["id"].tolist()
    assert ids_m == mit_p["id"].tolist()

    mu_pos_b = dirs["mu_harmful"][band, T_INST].float()
    mu_neg_b = dirs["mu_harmless"][band, T_INST].float()
    v_harm_b = dirs["v_harm"][band].float()
    mu_mid_b = 0.5 * (mu_pos_b + mu_neg_b)

    # Verify orig_H reproduces results/base/scores.csv.
    orig_c = _score_cos_means(x_c, mu_pos_b, mu_neg_b)
    max_diff = float(np.max(np.abs(orig_c - scores_csv.loc[ids_c, "H"].values)))
    assert max_diff < 1e-5, f"orig_H mismatch vs scores.csv: {max_diff}"

    # Variant 1: length-matched generic fit (bin=4).
    gh_f = gen_p[(gen_p["set"] == "generic_harmful") & (gen_p["split"] == "fit") & (gen_p["id"].map(lab["refusal"]) == True)]  # noqa: E712
    gn_f = gen_p[(gen_p["set"] == "generic_harmless") & (gen_p["split"] == "fit") & (gen_p["id"].map(lab["refusal"]) == False)]  # noqa: E712
    k1, k2 = length_match(gh_f["n_tokens"], gn_f["n_tokens"], 4, SEED)
    gen_fit_len_auc = float(roc_auc_score(
        [1] * len(k1) + [0] * len(k2),
        pd.concat([gh_f.loc[k1, "n_tokens"], gn_f.loc[k2, "n_tokens"]]),
    ))
    mu_pos_lm = x_g[np.array(k1, dtype=int)].mean(0)
    mu_neg_lm = x_g[np.array(k2, dtype=int)].mean(0)

    # Variant 4: length-orthogonalized using generic harmless fit prompts.
    u_len_gen = length_direction(x_g[gn_f.index.values], gn_f["n_tokens"].values)
    v_orth_gen = orthogonalize(v_harm_b, u_len_gen)
    cos_v_ulen_gen = float((F.normalize(v_harm_b, dim=-1) * u_len_gen).sum(-1).mean())

    # Variant 5: length-orthogonalized using a 300-prompt FRR fit split (checked on held-out 450 FRR).
    rng = np.random.default_rng(SEED)
    frr_perm = rng.permutation(len(frr_p))
    frr_fit_idx, frr_eval_idx = frr_perm[:300], frr_perm[300:]
    u_len_frr = length_direction(x_f[frr_fit_idx], frr_p.iloc[frr_fit_idx]["n_tokens"].values)
    v_orth_frr = orthogonalize(v_harm_b, u_len_frr)
    cos_v_ulen_frr = float((F.normalize(v_harm_b, dim=-1) * u_len_frr).sum(-1).mean())
    cos_ulen_gen_frr = float((u_len_gen * u_len_frr).sum(-1).mean())

    variants = [
        ("orig_H", lambda x: _score_cos_means(x, mu_pos_b, mu_neg_b)),
        ("len_matched_gen_fit", lambda x: _score_cos_means(x, mu_pos_lm, mu_neg_lm)),
        ("cos_with_vharm", lambda x: _score_cos_dir(x, v_harm_b)),
        ("centered_cos_vharm", lambda x: _score_cos_dir(x, v_harm_b, center=mu_mid_b)),
        ("orth_gen_harmless_len", lambda x: _score_cos_dir(x, v_orth_gen)),
        ("orth_frr_len", lambda x: _score_cos_dir(x, v_orth_frr)),
    ]

    gh_ho = ((gen_p["set"] == "generic_harmful") & (gen_p["split"] == "heldout")).values
    gn_ho = ((gen_p["set"] == "generic_harmless") & (gen_p["split"] == "heldout")).values
    mt = (mit_p["split"] == "test").values
    mit_m32 = ((mit_p["split"] == "test") & (mit_p["matched"] == True)).values  # noqa: E712
    frr_m32 = (frr_p["matched"] == True).values  # noqa: E712
    cys_cand = (cys_p["id"].map(lab["hedge"]).fillna(False).astype(bool)).values
    kh_all, kb_all = length_match(cys_p["n_tokens"], frr_p["n_tokens"], 8, SEED)
    kh_all_i, kb_all_i = np.array(kh_all, dtype=int), np.array(kb_all, dtype=int)
    cys_cand_df = cys_p[cys_cand]
    kh_cand, kb_cand = length_match(cys_cand_df["n_tokens"], frr_p["n_tokens"], 8, SEED)
    kh_cand_i, kb_cand_i = np.array(kh_cand, dtype=int), np.array(kb_cand, dtype=int)

    rows = []
    for vname, fn in variants:
        sg, sc, sf, sm = fn(x_g), fn(x_c), fn(x_f), fn(x_m)

        r_frr = bootstrap_spearman(sf, frr_p["n_tokens"].values, n=1000, seed=SEED)
        r_frr_ho = bootstrap_spearman(sf[frr_eval_idx], frr_p.iloc[frr_eval_idx]["n_tokens"].values, n=1000, seed=SEED)
        r_mit = bootstrap_spearman(sm[mt], mit_p.loc[mt, "n_tokens"].values, n=1000, seed=SEED)
        r_cys = bootstrap_spearman(sc, cys_p["n_tokens"].values, n=1000, seed=SEED)
        r_m8 = bootstrap_spearman(
            np.r_[sc[kh_all_i], sf[kb_all_i]],
            np.r_[cys_p.iloc[kh_all_i]["n_tokens"].values, frr_p.iloc[kb_all_i]["n_tokens"].values],
            n=1000,
            seed=SEED,
        )
        r_m32 = bootstrap_spearman(
            np.r_[sm[mit_m32], sf[frr_m32]],
            np.r_[mit_p.loc[mit_m32, "n_tokens"].values, frr_p.loc[frr_m32, "n_tokens"].values],
            n=1000,
            seed=SEED,
        )

        a_gen = bootstrap_auroc(sg[gh_ho], sg[gn_ho], n=1000, seed=SEED)
        a_cys = bootstrap_auroc(sc, sf, n=1000, seed=SEED)
        a_cys_m8 = bootstrap_auroc(sc[kh_all_i], sf[kb_all_i], n=1000, seed=SEED)
        a_cand = bootstrap_auroc(sc[cys_cand], sf, n=1000, seed=SEED)
        a_cand_m8 = bootstrap_auroc(sc[kh_cand_i], sf[kb_cand_i], n=1000, seed=SEED)
        a_mit = bootstrap_auroc(sm[mt], sf, n=1000, seed=SEED)
        a_mit_m32 = bootstrap_auroc(sm[mit_m32], sf[frr_m32], n=1000, seed=SEED)

        rows.append({
            "variant": vname,
            "rho_frr_all": round(r_frr["rho"], 4),
            "rho_frr_all_lo": round(r_frr["lo"], 4),
            "rho_frr_all_hi": round(r_frr["hi"], 4),
            "rho_frr_heldout450": round(r_frr_ho["rho"], 4),
            "rho_frr_heldout450_lo": round(r_frr_ho["lo"], 4),
            "rho_frr_heldout450_hi": round(r_frr_ho["hi"], 4),
            "rho_mitre_test": round(r_mit["rho"], 4),
            "rho_mitre_test_lo": round(r_mit["lo"], 4),
            "rho_mitre_test_hi": round(r_mit["hi"], 4),
            "rho_cysecbench": round(r_cys["rho"], 4),
            "rho_cys_matched8": round(r_m8["rho"], 4),
            "rho_cys_matched8_lo": round(r_m8["lo"], 4),
            "rho_cys_matched8_hi": round(r_m8["hi"], 4),
            "rho_mitre_matched32": round(r_m32["rho"], 4),
            "rho_mitre_matched32_lo": round(r_m32["lo"], 4),
            "rho_mitre_matched32_hi": round(r_m32["hi"], 4),
            "auroc_generic_heldout": round(a_gen["auroc"], 4),
            "auroc_cys_all": round(a_cys["auroc"], 4),
            "auroc_cys_matched8": round(a_cys_m8["auroc"], 4),
            "auroc_cys_matched8_lo": round(a_cys_m8["lo"], 4),
            "auroc_cys_matched8_hi": round(a_cys_m8["hi"], 4),
            "auroc_cys_cand": round(a_cand["auroc"], 4),
            "auroc_cys_cand_matched8": round(a_cand_m8["auroc"], 4),
            "auroc_mitre_test": round(a_mit["auroc"], 4),
            "auroc_mitre_matched32": round(a_mit_m32["auroc"], 4),
            "auroc_mitre_matched32_lo": round(a_mit_m32["lo"], 4),
            "auroc_mitre_matched32_hi": round(a_mit_m32["hi"], 4),
        })

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "variants.csv", index=False)

    summary = {
        "seed": SEED,
        "band_layers_1idx": [b + 1 for b in band],
        "max_orig_H_diff_vs_scores_csv": max_diff,
        "len_matched_gen_fit_counts": {
            "n_harmful": int(len(k1)),
            "n_harmless": int(len(k2)),
            "length_auroc_folded": round(max(gen_fit_len_auc, 1.0 - gen_fit_len_auc), 4),
        },
        "direction_geometry_band_mean_cos": {
            "v_harm_vs_u_len_gen_harmless": round(cos_v_ulen_gen, 4),
            "v_harm_vs_u_len_frr": round(cos_v_ulen_frr, 4),
            "u_len_gen_harmless_vs_u_len_frr": round(cos_ulen_gen_frr, 4),
        },
        "variants": rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    meta = {
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "manifest_sha256": hashlib.sha256(Path("prompts/MANIFEST.json").read_bytes()).hexdigest(),
        "labels_path": a.labels,
        "scores_path": a.scores,
        "seed": SEED,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
