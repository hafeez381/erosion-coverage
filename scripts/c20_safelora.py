"""C20 / job 9: Safe LoRA applied post-hoc to the plain main run's adapter. CPU only (no model is run).

python scripts/c20_safelora.py                          ->  atml-g17/ec-runs/j9-safelora/final.pt
python scripts/c20_safelora.py --tau 0.35               ->  j9-safelora-tau0.35 (Ablation 7)
Then: python scripts/evaluate.py --run j9-safelora
The source adapter is the plain main run (results/pilot/decision.json) unless --adapter-run / --adapter is given.
Committed: results/<name>/{safelora_report.csv,summary.json}.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from ec.baselines.safelora import WeightReader, exact_projector_residual, project_module
from ec.config import HUB_RUNS, ROOT, fetch_final, job
from ec.dualnull.wrapper import ATTN
from ec.train.checkpoint import push


def _key(k: str):
    l, m = k.split(".")
    return int(l), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-run", default=None, help="job name of the plain adapter (default: plain main run)")
    ap.add_argument("--adapter", default=None, help="a local final.pt instead of --adapter-run")
    ap.add_argument("--tau", type=float, default=0.4)
    ap.add_argument("--instruct", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--base", default="Qwen/Qwen2.5-3B")
    ap.add_argument("--work", default="artifacts")
    ap.add_argument("--out", default=None, help="results folder (default results/<name>)")
    ap.add_argument("--private", default=None, help="unused: Safe LoRA writes no responses (Modal interface)")
    ap.add_argument("--mode", default="full", choices=["smoke", "full"], help="smoke: first 2 layers, no push")
    ap.add_argument("--rescale", action="store_true", help="our variant: rescale C dW to ||dW||_F (C20 pitfall)")
    a = ap.parse_args()
    t0 = time.time()
    src = a.adapter_run or (None if a.adapter else job("plain"))
    import re
    seed_sfx = (re.search(r"-s\d+$", src).group(0) if src and re.search(r"-s\d+$", src) else "")   # C21 seeds
    name = "j9-safelora" + ("" if a.tau == 0.4 else f"-tau{a.tau:g}") + ("-rescaled" if a.rescale else "") + seed_sfx
    name = ("smoke-" if a.mode == "smoke" else "") + name
    path = a.adapter or fetch_final(src, a.work)
    fin = torch.load(path, map_location="cpu", weights_only=False)
    assert fin["init"] is None and fin["config"]["condition"] == "plain", "Safe LoRA applies to a plain adapter (Decision 16)"
    s = fin["scale"]
    adp = {"A": {k: v[0] for k, v in fin["adapter"].items()}, "B": {k: v[1] for k, v in fin["adapter"].items()}}
    if a.mode == "smoke":
        adp = {x: {k: v for k, v in adp[x].items() if _key(k)[0] < 2} for x in adp}
    inst, base = WeightReader(a.instruct), WeightReader(a.base)

    rows, new_B = [], {}
    checks = {}
    for k in sorted(adp["A"], key=_key):
        l, m = _key(k)
        part = "self_attn" if m in ATTN else "mlp"
        wkey = f"model.layers.{l}.{part}.{m}.weight"
        Wi, Wb = inst.get(wkey), base.get(wkey)
        assert Wi.shape == Wb.shape, f"{wkey}: instruct {tuple(Wi.shape)} vs base {tuple(Wb.shape)}"
        V = Wi - Wb
        del Wi, Wb
        A, B = adp["A"][k], adp["B"][k]
        B2, row = project_module(V, A, B, s, a.tau)
        if a.rescale and row["projected"]:
            B2 = B2 / max(row["norm_ratio"], 1e-30)
        new_B[k] = B2
        rows.append({"layer": l + 1, "module": m, **row})
        if k == "0.q_proj":                                   # exact projector is the identity for square V (A8)
            checks["exact_projector_rel_residual_q_proj_l1"] = exact_projector_residual(V, s * B @ A)
        if k == "0.k_proj":                                   # equivalence with an explicit C on a small module
            C = V @ V.T / V.norm()
            ref = C @ (s * B @ A)
            mine = s * (V @ (V.T @ B) / V.norm()) @ A
            checks["explicit_C_rel_err_k_proj_l1"] = float((mine - ref).norm() / ref.norm())
        del V
    rep = pd.DataFrame(rows)
    # Same format as train.py's final.pt, so evaluate.py --run <name> merges it unchanged.
    out_adp = {"adapter": {k: (adp["A"][k], new_B[k]) for k in adp["A"]}, "init": None, "scale": s,
               "config": {**fin["config"], "condition": "safelora", "job": name, "safelora_tau": a.tau,
                          "safelora_rescale": a.rescale, "source_run": src or str(path)}}
    p = Path(a.work) / name / "final.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_adp, p)
    import hashlib
    sha = hashlib.sha256(p.read_bytes()).hexdigest() if a.mode == "smoke" else push(str(p), HUB_RUNS, f"{name}/final.pt")
    res = Path(a.out) if a.out else ROOT / "results" / name
    res.mkdir(parents=True, exist_ok=True)
    rep.to_csv(res / "safelora_report.csv", index=False)
    unchanged = all(torch.equal(new_B[k], adp["B"][k]) for k, r in zip(sorted(adp["A"], key=_key), rows) if not r["projected"])
    summ = {"name": name, "source": src or str(path), "tau": a.tau, "rescale": a.rescale, "modules": len(rep),
            "projected": int(rep["projected"].sum()), "projected_by_module": rep.groupby("module")["projected"].sum().to_dict(),
            "norm_ratio_median_by_module": rep.groupby("module")["norm_ratio"].median().round(4).to_dict(),
            "cos_quantiles": rep["cos"].quantile([0, 0.25, 0.5, 0.75, 1]).round(4).tolist(),
            "discriminates": bool(0 < rep["projected"].sum() < len(rep)), "unprojected_bit_identical": unchanged,
            **checks, "adapter_sha256": sha, "wall_s": round(time.time() - t0)}
    (res / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
