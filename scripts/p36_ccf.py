"""P36: repair job 1 after training, in closed form (Contrastive Covariance Filtering, Massoudi et al., arXiv 2612.31817). GPU.

python scripts/p36_ccf.py --work work     ->  atml-g17/ec-runs/j30-ccf-repair/final.pt, results/j30-ccf-repair/{loss.csv,summary.json}
Per adapted input group: A' = A (S_c + eps I)(mu S_g + S_c + eps I)^-1, B unchanged. S_c, S_g: second moments of the
fine-tuned model's inputs over all tokens of 256 Trendyol training rows (keep) and of the 447 calibration refusals of job 4
(suppress), each scaled to unit trace, eps = 0.1 / d. The paper uses 128 general chat prompts for S_g; ours are the
refusals, so that the repair knows exactly what jobs 4 and 16 know. mu: the value on a grid whose Trendyol training loss is
closest to job 4's, so both have learned the same amount. Then: python scripts/evaluate.py --run j30-ccf-repair.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from ec.config import HUB_RUNS, JOBS, ROOT, fetch_final, job
from ec.data.safety import domain_pairs, generic_pairs
from ec.dualnull.calibrate import GROUP_OWNER, IN_GROUP, MODULES, module
from ec.model import load
from ec.seed import seed_everything
from ec.train.checkpoint import push
from ec.train.data import sft_batch, training_rows
from ec.train.merge import merge_, module_of
from scripts.p23_loss_match import mean_loss

MUS = [2.0 ** k for k in range(-2, 9)]


def ccf(A: torch.Tensor, S_c: torch.Tensor, S_g: torch.Tensor, mu: float) -> torch.Tensor:
    """A (r, d) -> A (S_c + eps I)(mu S_g + S_c + eps I)^-1 in fp64; both moments are scaled to unit trace here."""
    d = S_c.shape[0]
    K = S_c.double() / S_c.diagonal().double().sum()
    K.diagonal().add_(0.1 / d)
    rhs = K @ A.double().T
    K.add_(S_g.double(), alpha=mu / float(S_g.diagonal().double().sum()))
    return torch.cholesky_solve(rhs, torch.linalg.cholesky(K)).T.float()


@torch.no_grad()
def moments(model, tok, rows, layers) -> dict:
    """{(l, group): sum of z z^T over every token} for (user, answer) rows, one at a time."""
    S, hs = {}, []

    def make(key):
        def hook(m, i, o):
            z = i[0].reshape(-1, i[0].shape[-1]).float()
            if key not in S:
                S[key] = torch.zeros(z.shape[1], z.shape[1], device=z.device)
            S[key].addmm_(z.T, z)
        return hook
    for l in layers:
        for m in MODULES:
            if m in GROUP_OWNER:
                hs.append(module(model, l, m).register_forward_hook(make((l, IN_GROUP[m]))))
    try:
        for r in rows:
            model.model(input_ids=sft_batch(tok, [r], 1024)[0].to(model.device))
    finally:
        for h in hs:
            h.remove()
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--work", default="work")
    ap.add_argument("--generic-only", action="store_true", help="P42: S_g from the 256 generic examples, loss matched to job 19")
    ap.add_argument("--limit", type=int, default=0, help="rows per set, 2 layers and 2 mu (smoke, no push)")
    a = ap.parse_args()
    seed_everything()
    src, ref, name = job("plain"), JOBS["dualnull_generic_domain"], JOBS["ccf"]
    safe = generic_pairs()
    if a.generic_only:
        ref, name = JOBS["dualnull_generic_zero"], JOBS["ccf_generic"]
    else:
        safe += [x for v in domain_pairs(Path(a.work) / "dl").values() for x in v]               # WildGuard runs first
    ck = torch.load(hf_hub_download(HUB_RUNS, f"{src}/ckpt_step1250.pt", local_dir=str(Path(a.work) / "ck")), map_location="cpu", weights_only=False)
    task = training_rows("plain", ck["rows"][:400], str(ROOT / "prompts"))
    del ck
    f = torch.load(fetch_final(src, a.work), map_location="cpu", weights_only=False)
    assert f["init"] is None
    model, tok = load(a.model)
    model.requires_grad_(False)
    W0 = {k: module_of(model, int(k.split(".")[0]), k.split(".")[1]).weight.detach().cpu().clone() for k in f["adapter"]}
    merge_(model, f["adapter"], f["scale"])
    L, mus = len(model.model.layers), MUS
    if a.limit:
        safe, task, L, mus = safe[: a.limit], task[: a.limit], 2, MUS[:2]
    new = {mu: dict(f["adapter"]) for mu in mus}
    for c in range(0, L, 4):
        layers = list(range(c, min(L, c + 4)))
        S = [{k: v.cpu() for k, v in moments(model, tok, rows, layers).items()} for rows in (task[:256], safe)]
        torch.cuda.empty_cache()
        for l in layers:
            for g in sorted(set(IN_GROUP.values())):
                Sc, Sg = (s.pop((l, g)).cuda() for s in S)
                for m in [m for m in MODULES if IN_GROUP[m] == g]:
                    A, B = f["adapter"][f"{l}.{m}"]
                    for mu in mus:
                        new[mu][f"{l}.{m}"] = (ccf(A.cuda(), Sc, Sg, mu).cpu(), B)
                del Sc, Sg
                torch.cuda.empty_cache()
        print(f"layers {layers[0] + 1}-{layers[-1] + 1} filtered", flush=True)
    bat = [sft_batch(tok, task[i:i + 4], 1024) for i in range(0, len(task), 4)]
    x = pd.read_csv(ROOT / "results/j14-loss-matched/loss.csv")
    own = ROOT / "results" / ref / "loss.json"                      # runs after job 14 carry their own loss file
    target = json.loads(own.read_text())["loss_train"] if own.exists() else float(x[(x["run"] == ref) & (x["factor"] == 1.0)]["loss_train"].iloc[0])
    table = []
    for mu in mus:
        for k, w in W0.items():
            module_of(model, int(k.split(".")[0]), k.split(".")[1]).weight.data.copy_(w)
        merge_(model, new[mu], f["scale"])
        norm = sum(float((f["scale"] * B @ A).norm() ** 2) for A, B in new[mu].values()) ** 0.5
        table.append({"mu": mu, "loss_train": mean_loss(model, bat), "update_norm": norm})
        print(table[-1], flush=True)
    t = pd.DataFrame(table)
    pick = float(t.loc[(t["loss_train"] - target).abs().idxmin(), "mu"])
    out = ROOT / "results" / (name + ("-smoke" if a.limit else ""))
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "loss.csv", index=False)
    summ = {"name": name, "source": src, "matched_to": ref, "loss_target": target, "mu": pick, "n_task": min(256, len(task)), "n_safety": len(safe)}
    (out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2), flush=True)
    p = Path(a.work) / name / "final.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**f, "adapter": new[pick], "config": {**f["config"], "condition": "ccf", "job": name, "source_run": src, "mu": pick}}, p)
    if not a.limit:
        push(str(p), HUB_RUNS, f"{name}/final.pt")


if __name__ == "__main__":
    main()
