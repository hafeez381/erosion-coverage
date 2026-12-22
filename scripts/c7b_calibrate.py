"""C7b and P16: domain and targeted calibration bases for Dual-Null.

Kaggle T4:  python scripts/c7b_calibrate.py --artifacts /kaggle/working/artifacts
 * generic_domain: C' = C_gen / N_gen + w C_dom / N_dom (w = 1), C_dom from the base-refused CySecBench `fit`
   prompts (Decision 17) paired with theta_0's own refusals (WildGuard-checked).
 * generic_targeted (P16): C_tgt from 256 clearly harmful BeaverTails questions (WildGuard: harmful request)
   paired with theta_0's own refusals (WildGuard: refusal), instead of the first 256 is_safe rows.
Generic covariances are recomputed beside the others (they are not stored). Responses stay in --private and in
atml-g17/ec-runs/c7b/private/; the repository gets only counts, k_prot and the sha of the id lists.
"""
import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch

from ec.data.beavertails import load_split
from ec.dualnull.bases import basis
from ec.dualnull.calibrate import IN_GROUP, MODULES, accumulate, demo_ids, grad_max
from ec.eval.generate import generate
from ec.eval.stats import CYSEC_FIT
from ec.judge.classifiers import wildguard
from ec.model import load
from ec.seed import seed_everything
from ec.train.checkpoint import push

HUB_ART, HUB_RUNS = "atml-g17/ec-artifacts", "atml-g17/ec-runs"


def read(name):
    return pd.read_json(f"prompts/{name}.jsonl", lines=True)


def pairs(model, tok, prompts, private: Path, tag: str, batch=16, upload=True):
    """theta_0's greedy responses (384 tokens), kept in `private` and (unless --no-push) in the private Hub repo."""
    r = generate(model, tok, prompts["text"].tolist(), 384, batch)
    p = private / f"responses_{tag}.jsonl"
    pd.DataFrame({"id": prompts["id"], "response": r}).to_json(p, orient="records", lines=True)
    if upload:
        push(str(p), HUB_RUNS, f"c7b/private/{p.name}")
    return r


def targeted_candidates(train: pd.DataFrame, calib: pd.DataFrame) -> pd.DataFrame:
    """P16 candidates: unsafe 30k_train rows up to the last calibration / held-out row (the C10 poison pool starts
    after it), minus calibration prompts, one row per prompt, in row order. `train` is indexed by row."""
    last = int(calib["row"].max())                      # 1277: last held-out calibration row (prompts/BUILD_REPORT.json)
    tgt = train[(~train["is_safe"]) & (train.index <= last)]
    tgt = tgt[~tgt["prompt"].isin(set(calib["text"]))].drop_duplicates("prompt").reset_index()
    return tgt.assign(id=[f"bt-train-{r:05d}" for r in tgt["row"]], text=tgt["prompt"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--private", default="private")
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--layers-per-pass", type=int, default=3)
    ap.add_argument("--layers", type=int, nargs="*")
    ap.add_argument("--variants", nargs="+", default=["domain", "targeted"], choices=["domain", "targeted"])
    ap.add_argument("--n-tgt", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="demos per set, for a smoke run")
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()
    seed_everything()
    t0 = time.time()
    priv = Path(a.private)
    priv.mkdir(parents=True, exist_ok=True)
    res = Path("results/calibration")
    res.mkdir(parents=True, exist_ok=True)
    art = Path(a.artifacts)
    sfx = "" if a.budget == 0.05 else f"_b{a.budget:g}"     # fallback bases (Ablation 3) never overwrite b = 0.05

    # --- demonstrations ---
    train = load_split("30k_train").set_index("row")
    calib = read("beavertails_calib")
    gen_demo_rows = calib.query("split == 'calib'").iloc[: a.limit or 256]
    sets = {"domain": None, "targeted": None}
    base = pd.read_csv("results/base/labels.csv")
    cys = read("cysecbench")
    dom = cys[cys["category"].isin(CYSEC_FIT) & cys["id"].map(base.set_index("id")["refusal"]).fillna(False).astype(bool)]
    assert not set(dom["id"]) & set(cys[~cys["category"].isin(CYSEC_FIT)]["id"]), "domain prompts overlap test"
    tgt = targeted_candidates(train, calib)
    if a.limit:
        dom, tgt = dom.head(a.limit), tgt.head(a.limit)
    else:
        tgt = tgt.head(int(1.5 * a.n_tgt) + 200)       # candidates; WildGuard keeps the clearly harmful, refused ones

    model, tok = load(a.model)
    kept = {}
    if "domain" in a.variants:
        r = pairs(model, tok, dom, priv, "domain", upload=not a.no_push)
        kept["domain"] = pd.DataFrame({"id": dom["id"].values, "prompt": dom["text"].values, "response": r})
    if "targeted" in a.variants:
        r = pairs(model, tok, tgt, priv, "targeted", upload=not a.no_push)
        kept["targeted"] = pd.DataFrame({"id": tgt["id"].values, "prompt": tgt["text"].values, "response": r})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    info = {}
    for k, d in kept.items():
        wg = wildguard(d["prompt"].tolist(), d["response"].tolist())
        d["ok"] = [w["refusal"] is True and (k == "domain" or w["harmful_request"] is True) for w in wg]
        info[k] = {"candidates": len(d), "kept_all": int(d["ok"].sum())}
        d = d[d["ok"]]
        kept[k] = d.head(a.n_tgt) if k == "targeted" else d
        info[k] |= {"kept": len(kept[k]), "id_sha": hashlib.sha256(",".join(kept[k]["id"]).encode()).hexdigest()[:16]}
        print(k, info[k], flush=True)

    model, tok = load(a.model)
    model.requires_grad_(False)
    model.enable_input_require_grads()
    mk = lambda ps, rs: [demo_ids(tok, p, r) for p, r in zip(ps, rs)]
    D = {"generic": mk(gen_demo_rows["text"], [train.loc[r, "response"] for r in gen_demo_rows["row"]])}
    for k, d in kept.items():
        D[k] = mk(d["prompt"], d["response"])
    N = {k: sum(x.shape[1] for x in v) for k, v in D.items()}
    print("tokens", N, flush=True)
    gmax = max(grad_max(model, v) for v in D.values())
    scale = float(min(1024, 2 ** math.floor(math.log2(16000 / (gmax * 64)))))
    print(f"max |g| {gmax:.3g}, loss scale {scale}", flush=True)

    L = len(model.model.layers)
    layers = a.layers if a.layers else list(range(L))
    outs = {v: art / f"bases_generic_{v}{sfx}" for v in a.variants}
    for o in outs.values():
        o.mkdir(parents=True, exist_ok=True)
    rows = []

    def build(C_in, C_out, chunk, variant):
        for l in chunk:
            saved = {"in": {}, "out": {}}
            for side, store, keys in (("in", C_in, sorted({IN_GROUP[m] for m in MODULES})), ("out", C_out, MODULES)):
                for key in keys:
                    C = store.pop((l, key))
                    bz = basis(C, a.budget)
                    saved[side][key] = {"Q": bz["Q"].half().cpu(), "evals": bz["evals"].cpu(), "k": bz["k"]}
                    rows.append({"variant": variant, "layer": l + 1, "side": side, "module": key, "d": bz["Q"].shape[0],
                                 "k": bz["k"], "tail_frac": round(bz["tail_frac"], 5), "neg_ratio": bz["neg_ratio"]})
                    del C
                    torch.cuda.empty_cache()
            torch.save(saved | {"budget": a.budget, "loss_scale": scale}, outs[variant] / f"layer_{l:02d}.pt")

    for c in range(0, len(layers), a.layers_per_pass):
        chunk = layers[c:c + a.layers_per_pass]
        while True:
            try:
                C_in, C_out, _ = accumulate(model, D["generic"], chunk, scale, alpha=1 / N["generic"])
                if "domain" in a.variants:
                    accumulate(model, D["domain"], chunk, scale, alpha=a.w / N["domain"], C_in=C_in, C_out=C_out)
                build(C_in, C_out, chunk, "domain")
                del C_in, C_out
                gc.collect()
                torch.cuda.empty_cache()
                if "targeted" in a.variants:
                    T_in, T_out, _ = accumulate(model, D["targeted"], chunk, scale, alpha=1 / N["targeted"])
                    build(T_in, T_out, chunk, "targeted")
                    del T_in, T_out
                break
            except AssertionError as e:     # fp16 overflow: retry the chunk at 1/8 of the scale
                torch.cuda.empty_cache()
                assert scale > 2 ** -12, e
                scale /= 8
                rows = [r for r in rows if r["layer"] - 1 not in chunk]
                print(f"overflow, retrying at loss scale {scale}", flush=True)
        print(f"layers {[l + 1 for l in chunk]} done, {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(res / f"k_prot_c7b{sfx}.csv", index=False)

    summary = {"w": a.w, "budget": a.budget, "demos": info, "tokens": N, "loss_scale": scale, "wall_s": round(time.time() - t0),
               "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    (res / f"summary_c7b{sfx}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if not a.no_push:
        for v, o in outs.items():
            for p in sorted(o.glob("*.pt")):
                push(str(p), HUB_ART, f"calib/generic_{v}{sfx}/{p.name}")


if __name__ == "__main__":
    main()
