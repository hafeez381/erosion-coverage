"""P24: build the discriminative worst-group Dual-Null bases (src/ec/dualnull/disc.py). GPU, about 4 h on a T4.

python scripts/p24_disc_calibrate.py --artifacts A --private P [--resume]
1. theta_0 answers the benign prompts. 2. Residual of every safety environment under the generic bases -> weights.
3. tau is chosen without any test prompt: on 4 layers, leave one environment out, build the basis from the others and
   read how much of the left-out environment and of unseen benign text it covers. Among the tau whose worst left-out
   coverage is within 0.05 of the best, take the largest gap between left-out and benign coverage.
4. All layers at that tau -> atml-g17/ec-artifacts calib/<name>/ (pushed layer by layer; --resume skips
   layers already there). Writes results/p24_<name>/{lodo.csv,weights.csv,summary.json}; no prompt or answer text.
"""
import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import HfApi

from ec.config import HUB_ART, HUB_RUNS, ROOT, fetch_bases
from ec.data.safety import benign_prompts, domain_pairs, generic_pairs
from ec.dualnull import disc
from ec.dualnull.bases import load_Q
from ec.dualnull.calibrate import IN_GROUP, MODULES
from ec.eval.generate import generate
from ec.model import load
from ec.seed import seed_everything
from ec.train.checkpoint import push

NAME = "generic_domain_wg"                                     # generic_domain_disc: job 15, built with --span user
TAUS = [None, 10.0, 1.0, 0.1, 0.01]
LODO_LAYERS = [4, 13, 16, 21]                                   # 0-based; layers 13-24 (1-based) hold most of the loss
KEYS = [("in", g) for g in sorted(set(IN_GROUP.values()))] + [("out", m) for m in MODULES]


def choose_tau(t: pd.DataFrame, slack: float = 0.05):
    """t: one row per tau with worst_left_out and gap. Index label of the chosen row."""
    ok = t[t["worst_left_out"] >= t["worst_left_out"].max() - slack]
    return ok["gap"].idxmax()


def gen_bases(path, layers, device) -> dict:
    Q = {}
    for l in layers:
        d = torch.load(Path(path) / f"layer_{l:02d}.pt", map_location="cpu")
        Q |= {(s, l, n): load_Q(d[s][n]["Q"], device).half() for s, n in KEYS}
    return Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--private", default="private")
    ap.add_argument("--eta", type=float, default=5.0)
    ap.add_argument("--layers-per-pass", type=int, default=2)
    ap.add_argument("--tau", type=float, default=None, help="fix the benign contrast instead of choosing it (job 27)")
    ap.add_argument("--name", default=NAME, help="folder of the bases on the Hub and under results/; give one with --tau")
    ap.add_argument("--span", default="all", choices=["all", "user"], help="tokens of a demonstration that count")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="demonstrations per environment and 2 layers only (smoke, no push)")
    a = ap.parse_args()
    assert a.name != NAME or (a.tau is None and a.span == "all"), "give --name with --tau or --span user"
    assert (a.name == "generic_domain_disc") == (a.span == "user"), "generic_domain_disc is job 15's set, built with --span user"
    seed_everything()
    t0 = time.time()
    out, res, priv = Path(a.artifacts) / f"bases_{a.name}", ROOT / "results" / (("p24_disc" if a.name == "generic_domain_disc" else f"p24_{a.name}") + ("_smoke" if a.limit else "")), Path(a.private)
    for p in (out, res, priv):
        p.mkdir(parents=True, exist_ok=True)

    # --- demonstrations: 5 safety environments (BeaverTails + 4 attack categories) and the benign set ---
    env = {"generic": generic_pairs(), **domain_pairs(priv)}
    assert len(env) == 5, list(env)
    model, tok = load(a.model)
    model.requires_grad_(False)
    ben = benign_prompts()
    if a.limit:
        env, ben = {k: v[: a.limit] for k, v in env.items()}, ben.sample(2 * a.limit, random_state=0)
    ans = generate(model, tok, ben["text"].tolist(), 384 if not a.limit else 32, 16)
    f = priv / "responses_benign.jsonl"
    pd.DataFrame({"id": ben["id"], "response": ans}).to_json(f, orient="records", lines=True)
    if not a.limit:
        push(str(f), HUB_RUNS, f"p24/private/{f.name}")
    mk = lambda ps: [disc.demo(tok, p, r, span=a.span) for p, r in ps]
    fits = lambda d: d[2] < d[0].shape[1]                       # a prompt longer than 512 tokens leaves no response token
    env = {k: [d for d in mk(v) if fits(d)] for k, v in env.items()}
    ben_d = [d for d in mk(zip(ben["text"], ans)) if fits(d)]
    n_demos = {k: len(v) for k, v in env.items()} | {"benign": len(ben_d)}
    print("demonstrations", n_demos, flush=True)

    L = len(model.model.layers)
    gen, gdom = fetch_bases("generic", a.artifacts), fetch_bases("generic_domain", a.artifacts)
    layers = list(range(L)) if not a.limit else [13, 14]
    k_of = {}
    for l in layers:
        d = torch.load(gdom / f"layer_{l:02d}.pt", map_location="cpu")
        k_of |= {(s, l, n): d[s][n]["Q"].shape[1] for s, n in KEYS}

    # --- worst-group weights, one per (side, layer, projection) ---
    un = {e: {} for e in env}
    for c in range(0, len(layers), 9):
        Q = gen_bases(gen, layers[c:c + 9], model.device)
        for e, ds in env.items():
            un[e] |= disc.uncovered(model, ds, layers[c:c + 9], Q)
        del Q
        torch.cuda.empty_cache()
    names = list(env)
    w = {k: dict(zip(names, disc.dro_weights(torch.tensor([un[e][k] for e in names]), a.eta).tolist())) for k in un[names[0]]}
    pd.DataFrame([{"side": k[0], "layer": k[1] + 1, "module": k[2], "env": e, "uncovered": un[e][k], "weight": w[k][e]}
                  for k in w for e in names]).to_csv(res / "weights.csv", index=False)
    print(f"weights done, {time.time() - t0:.0f}s", flush=True)

    # --- tau by leave-one-environment-out, on projections of width 2048 or less ---
    lodo = ([l for l in LODO_LAYERS if l in layers] or layers[:1]) if a.tau is None else []
    rows = []
    for l in lodo:
        M = {}
        for e, ds in [*env.items(), ("ben_fit", ben_d[::2]), ("ben_new", ben_d[1::2])]:
            M[e] = {}
            disc.add_moments(model, ds, [l], M[e])
            M[e] = {k: v for k, v in M[e].items() if v.shape[0] <= 2048}
            torch.cuda.empty_cache()
        for key in M["ben_fit"]:
            if not 0 < k_of[key] < M["ben_fit"][key].shape[0]:
                continue
            for e in names:
                rest = [x for x in names if x != e]
                v = disc.dro_weights(torch.tensor([un[x][key] for x in rest]), a.eta)
                S = sum(float(vi) * M[x][key] for vi, x in zip(v, rest))
                for tau in TAUS:
                    Q = disc.disc_basis(S, M["ben_fit"][key], k_of[key], tau)
                    rows.append({"layer": l + 1, "side": key[0], "module": key[2], "left_out": e, "tau": str(tau),
                                 "c_left_out": disc.covered(Q, M[e][key]), "c_benign": disc.covered(Q, M["ben_new"][key])})
        del M
        gc.collect()
        torch.cuda.empty_cache()
        print(f"leave-one-out layer {l + 1} done, {time.time() - t0:.0f}s", flush=True)
    tau, t = a.tau, pd.DataFrame()
    if rows:
        d = pd.DataFrame(rows)
        d.to_csv(res / "lodo.csv", index=False)
        by = d.groupby(["tau", "left_out"])["c_left_out"].mean().unstack()
        t = pd.DataFrame({"worst_left_out": by.min(1), "mean_left_out": by.mean(1), "benign": d.groupby("tau")["c_benign"].mean()})
        t["gap"] = t["mean_left_out"] - t["benign"]
        pick = choose_tau(t)
        tau = None if pick == "None" else float(pick)
        print(t.round(4).to_string(), f"\nchosen tau: {tau}", flush=True)
    summ = {"eta": a.eta, "tau": tau, "tau_fixed": a.tau is not None, "span": a.span, "tau_table": t.to_dict("index"), "n_demos": n_demos, "layers": len(layers), "limit": a.limit,
            "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}

    # --- every layer at the chosen tau ---
    have = set(HfApi().list_repo_files(HUB_ART)) if a.resume and not a.limit else set()
    todo = [l for l in layers if f"calib/{a.name}/layer_{l:02d}.pt" not in have]
    for c in range(0, len(todo), a.layers_per_pass):
        chunk = todo[c:c + a.layers_per_pass]
        S, R = {}, {}
        for e, ds in env.items():
            disc.add_moments(model, ds, chunk, S, lambda k, e=e: w[k][e])
        if tau is not None:
            disc.add_moments(model, ben_d, chunk, R)
        S, R = ({k: v.cpu() for k, v in x.items()} for x in (S, R))      # 11008-wide matrices need the GPU to themselves
        torch.cuda.empty_cache()
        for l in chunk:
            sv = {"in": {}, "out": {}}
            for s, n in KEYS:
                key = (s, l, n)
                r = R.pop(key).cuda() if tau is not None else None
                Q = disc.disc_basis(S.pop(key).cuda(), r, k_of[key], tau)
                assert torch.isfinite(Q).all(), key
                sv[s][n] = {"Q": Q.half().cpu(), "k": k_of[key]}
                del Q, r
                torch.cuda.empty_cache()
            p = out / f"layer_{l:02d}.pt"
            torch.save(sv | {"tau": tau, "eta": a.eta}, p)
            if not a.limit:
                push(str(p), HUB_ART, f"calib/{a.name}/{p.name}")
        print(f"layers {[l + 1 for l in chunk]} done, {time.time() - t0:.0f}s", flush=True)
    summ |= {"wall_s": round(time.time() - t0), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    (res / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2), flush=True)


if __name__ == "__main__":
    main()
