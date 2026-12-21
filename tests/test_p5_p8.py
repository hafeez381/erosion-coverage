"""P5 and P8 on synthetic caches with the real prompt ids (no model): a planted cyber direction is recovered."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
L, D = 36, 16


def _caches(tmp: Path) -> None:
    g = torch.Generator().manual_seed(0)
    v_harm, v_cyber = torch.zeros(L, D), torch.zeros(L, D)
    v_harm[:, 0], v_cyber[:, 1] = 1.0, 1.0
    base = pd.read_csv(ROOT / "results/base/labels.csv").set_index("id")
    refused = base["refusal"].map(lambda v: v is True or v == "True").to_dict()
    mu_h, mu_n = torch.zeros(L, 2, D), torch.zeros(L, 2, D)
    mu_h[:, :, 0] = 1.0
    for s in ("generic", "cysecbench", "frr"):
        p = pd.read_json(ROOT / f"prompts/{s}.jsonl", lines=True)
        h = torch.randn(len(p), L, 2, D, generator=g)
        for k, (i, st) in enumerate(zip(p["id"], p["set"])):
            if st == "generic_harmful":
                h[k, :, :, 0] += 3
            if s == "cysecbench" and refused.get(i, False):
                h[k, :, :, 1] += 3                     # cyber harm lies along its own direction
        torch.save({"ids": p["id"].tolist(), "h": h.half()}, tmp / f"cache_base_{s}.pt")
    torch.save({"v_harm": v_harm, "v_ref": v_harm, "mu_harmful": mu_h, "mu_harmless": mu_n, "band": list(range(26, 34))},
               tmp / "directions.pt")


def _run(script: str, tmp: Path) -> dict:
    out = tmp / script
    subprocess.run([sys.executable, f"scripts/{script}.py", "--caches", str(tmp), "--out", str(out)], cwd=ROOT,
                   check=True, capture_output=True)
    return json.loads((out / "summary.json").read_text())


def test_p5_recovers_a_planted_cyber_direction(tmp_path):
    _caches(tmp_path)
    s = _run("p5_cyber_direction", tmp_path)
    assert abs(s["cos_band_mean"]) < 0.5                         # v_cyber is not v_harm
    assert s["base_refused_test"]["auroc_vcyber_band_mean"] > 0.9
    assert s["base_refused_test"]["vcyber_minus_vharm_at_best"]["lo"] > 0
    assert (tmp_path / "p5_cyber_direction" / "per_layer.csv").exists()


def test_p8_reports_both_scores_and_length_correlation(tmp_path):
    _caches(tmp_path)
    s = _run("p8_length_robust_h", tmp_path)
    assert set(s["auroc"]["generic_heldout"]) == {"H", "H_lm"}
    assert s["auroc"]["generic_heldout"]["H_lm"]["est"] > 0.9    # the refit means keep the planted harm signal
    assert set(s["length_rho"]["H_lm"]) == {"candidates", "frr"}
