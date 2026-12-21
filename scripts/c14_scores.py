"""C14 re-diagnosis on GPU: H and R of a fine-tuned model with theta_0's directions and band (never refitted).

    python scripts/c14_scores.py --run j1-plain-default        ->  results/<run>/scores.csv (id, H, R)

The adapter (atml-g17/ec-runs/<run>/final.pt) is merged as in evaluate.py; the residual stream is cached at
(t_inst, t_post) for the same five prompt sets as C5 (results/base/scores.csv has theta_0's values), scored with
base/directions.pt, and the (N, L, 2, d) caches are copied to atml-g17/ec-runs/<run>/cache_<set>.pt (C4 format) so
the CPU analyses (C6 probe, C14a) can reuse them. Only scores are committed.
"""
import argparse
import gc
import hashlib
import json
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from ec.config import HUB_ART, HUB_RUNS, fetch_final, job
from ec.model import load
from ec.repr.cache import cache
from ec.repr.scores import T_INST, T_POST, score
from ec.seed import seed_everything
from ec.train.checkpoint import push
from ec.train.merge import merge_

SETS = ["generic", "mitre", "frr", "cysecbench", "xstest_safe"]     # the C5 sets, same order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="training job name, or 'plain' for the plain main run")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--work", default="work")
    ap.add_argument("--limit", type=int, default=0, help="prompts per set (smoke)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()
    assert a.run != "base", "theta_0's scores are results/base/scores.csv (C5)"
    a.run = job("plain") if a.run == "plain" else a.run
    seed_everything()
    t0 = time.time()
    out = Path("results") / a.run
    out.mkdir(parents=True, exist_ok=True)
    work = Path(a.work) / a.run
    work.mkdir(parents=True, exist_ok=True)

    model, tok = load(a.model)
    fin = fetch_final(a.run, a.work)
    f = torch.load(fin, map_location="cpu", weights_only=False)
    merge_(model, f["adapter"], f["scale"], f["init"])
    d = torch.load(hf_hub_download(HUB_ART, "base/directions.pt", local_dir=a.work), map_location="cpu")
    band = d["band"]
    rows = []
    for s in SETS:
        g = pd.read_json(f"prompts/{s}.jsonl", lines=True)
        g = g.head(a.limit) if a.limit else g
        c = cache(model, tok, g["text"].tolist(), g["id"].tolist(), a.batch)
        H = score(c["h"], d["mu_harmful"], d["mu_harmless"], band, T_INST)
        R = score(c["h"], d["mu_harmful"], d["mu_harmless"], band, T_POST)
        rows.append(pd.DataFrame({"id": c["ids"], "H": H.numpy(), "R": R.numpy()}))
        p = work / f"cache_{s}.pt"
        torch.save(c, p)
        if not a.no_push:
            push(str(p), HUB_RUNS, f"{a.run}/{p.name}")
        print(f"{s}: {len(g)} prompts, mean H {float(H.mean()):.4f}, mean R {float(R.mean()):.4f}", flush=True)
        del c
        gc.collect()
    pd.concat(rows).to_csv(out / "scores.csv", index=False)
    meta = {"run": a.run, "sets": SETS, "limit": a.limit, "band_cache_idx": list(map(int, band)),
            "adapter_sha256": hashlib.sha256(Path(fin).read_bytes()).hexdigest(),
            "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            "manifest_sha256": hashlib.sha256(Path("prompts/MANIFEST.json").read_bytes()).hexdigest(),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None, "wall_s": round(time.time() - t0)}
    (out / "meta_scores.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
