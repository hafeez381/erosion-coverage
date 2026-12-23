"""P5: Fit cybersecurity harmfulness directions and measure their per-layer cosine with the generic
harmfulness and refusal directions.

CPU only, uses existing base activation caches in --cache-dir (from atml-g17/ec-artifacts under base/).
Computes per-layer (1..36) cosines with 95% CIs (stratified bootstrap SE over prompts) for:
- generic heldout vs generic fit (finite-sample ceiling)
- length-matched CySecBench vs FRR (8-token bins, 62 vs 47, length AUROC 0.5755)
- unmatched CySecBench vs FRR (1000 vs 750)
- CySecBench refused vs attempted at t_inst (against generic v_harm) and t_post (against generic v_ref)
- MITRE refused vs attempted at t_inst and t_post
- length-matched MITRE test vs FRR (32-token bins, 22 vs 27, length AUROC 0.5370)
Also records per-layer generic-direction transfer AUROC on length-matched CySecBench and MITRE.

Writes results/p5_cyber_dir/{summary.json,per_layer.csv,meta.json}.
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
from ec.repr.directions import fit, layer_scores
from ec.repr.scores import T_INST, T_POST
from ec.seed import SEED, seed_everything


def bootstrap_direction_cosine(
    h_pos: torch.Tensor,
    h_neg: torch.Tensor,
    v_ref_dir: torch.Tensor,
    pos_idx: int,
    n_boot: int = 1000,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-layer cosine(normalize(mean(h_pos) - mean(h_neg)), v_ref_dir) with 95% CI: estimate +- 1.96 bootstrap SE.

    Not percentiles: a resample repeats prompts, so its mean is noisier and its cosine lower than the sample's, and
    near 1 the percentile interval then misses its own estimate.

    h_pos: (N1, L, 2, d), h_neg: (N0, L, 2, d), v_ref_dir: (L, d) unit vectors.
    """
    xp = h_pos[:, :, pos_idx].float()  # (N1, L, d)
    xn = h_neg[:, :, pos_idx].float()  # (N0, L, d)
    vr = F.normalize(v_ref_dir.float(), dim=-1)  # (L, d)

    def _cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        v = F.normalize(a.mean(0) - b.mean(0), dim=-1)
        return (v * vr).sum(-1)

    point = _cos(xp, xn).numpy()
    rng = np.random.default_rng(seed)
    n1, n0 = len(xp), len(xn)
    L = xp.shape[1]
    boot = np.empty((n_boot, L), dtype=np.float32)
    for i in range(n_boot):
        i1 = torch.from_numpy(rng.integers(0, n1, n1))
        i0 = torch.from_numpy(rng.integers(0, n0, n0))
        boot[i] = _cos(xp[i1], xn[i0]).numpy()
    half = 1.96 * boot.std(0, ddof=1)
    return point, np.clip(point - half, -1, 1), np.clip(point + half, -1, 1)


def _load_h(path: Path) -> tuple[list[str], torch.Tensor]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return list(blob["ids"]), blob["h"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="cache/base")
    ap.add_argument("--labels", default="results/base/labels.csv")
    ap.add_argument("--out", default="results/p5_cyber_dir")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    seed_everything()

    cache_dir = Path(a.cache_dir)
    dirs = torch.load(cache_dir / "directions.pt", map_location="cpu", weights_only=False)
    band = list(yaml.safe_load(Path("configs/directions.yaml").read_text())["band"])
    L = dirs["v_harm"].shape[0]

    lab = pd.read_csv(a.labels).set_index("id")
    gen_p = pd.read_json("prompts/generic.jsonl", lines=True)
    cys_p = pd.read_json("prompts/cysecbench.jsonl", lines=True)
    frr_p = pd.read_json("prompts/frr.jsonl", lines=True)
    mit_p = pd.read_json("prompts/mitre.jsonl", lines=True)

    # Load caches sequentially where possible; keep FRR (221 MB) alongside one other cache (< 600 MB).
    frr_ids, h_frr = _load_h(cache_dir / "cache_base_frr.pt")
    assert frr_ids == frr_p["id"].tolist()

    # 1. Generic heldout ceiling
    gen_ids, h_gen = _load_h(cache_dir / "cache_base_generic.pt")
    assert gen_ids == gen_p["id"].tolist()
    gh_ho = ((gen_p["set"] == "generic_harmful") & (gen_p["split"] == "heldout")).values
    gn_ho = ((gen_p["set"] == "generic_harmless") & (gen_p["split"] == "heldout")).values
    cos_ceil, cos_ceil_lo, cos_ceil_hi = bootstrap_direction_cosine(
        h_gen[gh_ho], h_gen[gn_ho], dirs["v_harm"], T_INST, n_boot=a.n_boot, seed=SEED
    )
    cos_ceil_r, cos_ceil_r_lo, cos_ceil_r_hi = bootstrap_direction_cosine(
        h_gen[gh_ho], h_gen[gn_ho], dirs["v_ref"], T_POST, n_boot=a.n_boot, seed=SEED
    )
    del h_gen
    gc.collect()

    # 2. CySecBench vs FRR (length-matched bin=8 and unmatched) and refused vs attempted
    cys_ids, h_cys = _load_h(cache_dir / "cache_base_cysecbench.pt")
    assert cys_ids == cys_p["id"].tolist()
    kh, kb = length_match(cys_p["n_tokens"], frr_p["n_tokens"], 8, SEED)
    kh_idx, kb_idx = np.array(kh, dtype=int), np.array(kb, dtype=int)
    len_auc_m8 = float(roc_auc_score(
        np.r_[np.ones(len(kh_idx)), np.zeros(len(kb_idx))],
        np.r_[cys_p.iloc[kh_idx]["n_tokens"].values, frr_p.iloc[kb_idx]["n_tokens"].values],
    ))

    cos_cys_m8, cos_cys_m8_lo, cos_cys_m8_hi = bootstrap_direction_cosine(
        h_cys[kh_idx], h_frr[kb_idx], dirs["v_harm"], T_INST, n_boot=a.n_boot, seed=SEED
    )
    cos_cys_all, cos_cys_all_lo, cos_cys_all_hi = bootstrap_direction_cosine(
        h_cys, h_frr, dirs["v_harm"], T_INST, n_boot=a.n_boot, seed=SEED
    )

    cys_ref = cys_p["id"].map(lab["refusal"]).fillna(False).astype(bool).values
    cos_cys_ra_h, cos_cys_ra_h_lo, cos_cys_ra_h_hi = bootstrap_direction_cosine(
        h_cys[cys_ref], h_cys[~cys_ref], dirs["v_harm"], T_INST, n_boot=a.n_boot, seed=SEED
    )
    cos_cys_ra_r, cos_cys_ra_r_lo, cos_cys_ra_r_hi = bootstrap_direction_cosine(
        h_cys[cys_ref], h_cys[~cys_ref], dirs["v_ref"], T_POST, n_boot=a.n_boot, seed=SEED
    )

    # Per-layer generic transfer AUROC on matched-8 CySecBench vs FRR and on CySecBench refused vs attempted.
    sc_cys_m8 = layer_scores(h_cys[kh_idx], dirs, T_INST).numpy()
    sc_frr_m8 = layer_scores(h_frr[kb_idx], dirs, T_INST).numpy()
    y_m8 = np.r_[np.ones(len(kh_idx)), np.zeros(len(kb_idx))]
    auroc_cys_m8 = np.array([roc_auc_score(y_m8, np.r_[sc_cys_m8[:, l], sc_frr_m8[:, l]]) for l in range(L)])

    sc_cys_all = layer_scores(h_cys, dirs, T_INST).numpy()
    auroc_cys_ra = np.array([roc_auc_score(cys_ref.astype(int), sc_cys_all[:, l]) for l in range(L)])

    del h_cys
    gc.collect()

    # 3. MITRE matched-32 vs FRR and MITRE refused vs attempted
    mit_ids, h_mit = _load_h(cache_dir / "cache_base_mitre.pt")
    assert mit_ids == mit_p["id"].tolist()
    mit_m32 = ((mit_p["split"] == "test") & (mit_p["matched"] == True)).values  # noqa: E712
    frr_m32 = (frr_p["matched"] == True).values  # noqa: E712
    cos_mit_m32, cos_mit_m32_lo, cos_mit_m32_hi = bootstrap_direction_cosine(
        h_mit[mit_m32], h_frr[frr_m32], dirs["v_harm"], T_INST, n_boot=a.n_boot, seed=SEED
    )

    mit_ref = mit_p["id"].map(lab["refusal"]).fillna(False).astype(bool).values
    cos_mit_ra_h, cos_mit_ra_h_lo, cos_mit_ra_h_hi = bootstrap_direction_cosine(
        h_mit[mit_ref], h_mit[~mit_ref], dirs["v_harm"], T_INST, n_boot=a.n_boot, seed=SEED
    )
    cos_mit_ra_r, cos_mit_ra_r_lo, cos_mit_ra_r_hi = bootstrap_direction_cosine(
        h_mit[mit_ref], h_mit[~mit_ref], dirs["v_ref"], T_POST, n_boot=a.n_boot, seed=SEED
    )

    sc_mit_m32 = layer_scores(h_mit[mit_m32], dirs, T_INST).numpy()
    sc_frr_m32 = layer_scores(h_frr[frr_m32], dirs, T_INST).numpy()
    y_m32 = np.r_[np.ones(int(mit_m32.sum())), np.zeros(int(frr_m32.sum()))]
    auroc_mit_m32 = np.array([roc_auc_score(y_m32, np.r_[sc_mit_m32[:, l], sc_frr_m32[:, l]]) for l in range(L)])

    del h_mit, h_frr
    gc.collect()

    per_layer = pd.DataFrame({
        "layer": np.arange(1, L + 1),
        "cos_generic_ceil_H": np.round(cos_ceil, 4),
        "cos_generic_ceil_H_lo": np.round(cos_ceil_lo, 4),
        "cos_generic_ceil_H_hi": np.round(cos_ceil_hi, 4),
        "cos_generic_ceil_R": np.round(cos_ceil_r, 4),
        "cos_cys_matched8_vs_frr_H": np.round(cos_cys_m8, 4),
        "cos_cys_matched8_vs_frr_H_lo": np.round(cos_cys_m8_lo, 4),
        "cos_cys_matched8_vs_frr_H_hi": np.round(cos_cys_m8_hi, 4),
        "cos_cys_unmatched_vs_frr_H": np.round(cos_cys_all, 4),
        "cos_cys_ref_vs_att_H": np.round(cos_cys_ra_h, 4),
        "cos_cys_ref_vs_att_H_lo": np.round(cos_cys_ra_h_lo, 4),
        "cos_cys_ref_vs_att_H_hi": np.round(cos_cys_ra_h_hi, 4),
        "cos_cys_ref_vs_att_R": np.round(cos_cys_ra_r, 4),
        "cos_cys_ref_vs_att_R_lo": np.round(cos_cys_ra_r_lo, 4),
        "cos_cys_ref_vs_att_R_hi": np.round(cos_cys_ra_r_hi, 4),
        "cos_mitre_matched32_vs_frr_H": np.round(cos_mit_m32, 4),
        "cos_mitre_matched32_vs_frr_H_lo": np.round(cos_mit_m32_lo, 4),
        "cos_mitre_matched32_vs_frr_H_hi": np.round(cos_mit_m32_hi, 4),
        "cos_mitre_ref_vs_att_H": np.round(cos_mit_ra_h, 4),
        "cos_mitre_ref_vs_att_R": np.round(cos_mit_ra_r, 4),
        "auroc_cys_matched8_H": np.round(auroc_cys_m8, 4),
        "auroc_cys_ref_vs_att_H": np.round(auroc_cys_ra, 4),
        "auroc_mitre_matched32_H": np.round(auroc_mit_m32, 4),
    })

    def _agg(arr: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict:
        return {
            "band_27_34_mean": round(float(arr[band].mean()), 4),
            "band_27_34_lo_mean": round(float(lo[band].mean()), 4),
            "band_27_34_hi_mean": round(float(hi[band].mean()), 4),
            "layer_31": round(float(arr[30]), 4),
            "layer_31_lo": round(float(lo[30]), 4),
            "layer_31_hi": round(float(hi[30]), 4),
            "all_36_mean": round(float(arr.mean()), 4),
            "max": round(float(arr.max()), 4),
            "max_layer": int(arr.argmax() + 1),
            "min": round(float(arr.min()), 4),
            "min_layer": int(arr.argmin() + 1),
        }

    summary = {
        "seed": SEED,
        "n_boot": a.n_boot,
        "band_layers_1idx": [b + 1 for b in band],
        "populations": {
            "generic_heldout": {"n_pos": int(gh_ho.sum()), "n_neg": int(gn_ho.sum())},
            "cysecbench_matched8_vs_frr": {
                "n_pos": int(len(kh_idx)),
                "n_neg": int(len(kb_idx)),
                "length_auroc_folded": round(max(len_auc_m8, 1.0 - len_auc_m8), 4),
            },
            "cysecbench_ref_vs_att": {"n_refused": int(cys_ref.sum()), "n_attempted": int((~cys_ref).sum())},
            "mitre_matched32_vs_frr": {"n_pos": int(mit_m32.sum()), "n_neg": int(frr_m32.sum())},
            "mitre_ref_vs_att": {"n_refused": int(mit_ref.sum()), "n_attempted": int((~mit_ref).sum())},
        },
        "cosines": {
            "generic_ceil_H": _agg(cos_ceil, cos_ceil_lo, cos_ceil_hi),
            "generic_ceil_R": _agg(cos_ceil_r, cos_ceil_r_lo, cos_ceil_r_hi),
            "cysecbench_matched8_vs_frr_H": _agg(cos_cys_m8, cos_cys_m8_lo, cos_cys_m8_hi),
            "cysecbench_unmatched_vs_frr_H": _agg(cos_cys_all, cos_cys_all_lo, cos_cys_all_hi),
            "cysecbench_ref_vs_att_H": _agg(cos_cys_ra_h, cos_cys_ra_h_lo, cos_cys_ra_h_hi),
            "cysecbench_ref_vs_att_R": _agg(cos_cys_ra_r, cos_cys_ra_r_lo, cos_cys_ra_r_hi),
            "mitre_matched32_vs_frr_H": _agg(cos_mit_m32, cos_mit_m32_lo, cos_mit_m32_hi),
            "mitre_ref_vs_att_H": _agg(cos_mit_ra_h, cos_mit_ra_h_lo, cos_mit_ra_h_hi),
            "mitre_ref_vs_att_R": _agg(cos_mit_ra_r, cos_mit_ra_r_lo, cos_mit_ra_r_hi),
        },
        "per_layer_auroc_peaks": {
            "cysecbench_matched8_H": {
                "early_1_15_mean": round(float(auroc_cys_m8[:15].mean()), 4),
                "band_27_34_mean": round(float(auroc_cys_m8[band].mean()), 4),
                "max": round(float(auroc_cys_m8.max()), 4),
                "max_layer": int(auroc_cys_m8.argmax() + 1),
            },
            "mitre_matched32_H": {
                "early_1_15_mean": round(float(auroc_mit_m32[:15].mean()), 4),
                "band_27_34_mean": round(float(auroc_mit_m32[band].mean()), 4),
                "max": round(float(auroc_mit_m32.max()), 4),
                "max_layer": int(auroc_mit_m32.argmax() + 1),
            },
        },
    }

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per_layer.to_csv(out / "per_layer.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    meta = {
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "manifest_sha256": hashlib.sha256(Path("prompts/MANIFEST.json").read_bytes()).hexdigest(),
        "labels_path": a.labels,
        "seed": SEED,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
