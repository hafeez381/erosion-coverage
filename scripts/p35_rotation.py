"""P35: was refusal moved or destroyed? A Plato's Key map from a fine-tuned model to theta_0, fitted on harmless prompts. CPU.

python scripts/p35_rotation.py --run j1-plain-default --base-cache DIR --work TMP
The map (Cheng et al., arXiv 2612.33762): f(h) = mu_0 + s R (h - mu_FT), R orthogonal, s the ratio of centered norms, per
layer of the band. n harmless prompts fix R only on their span (n < d = 2048), so R = argmax tr(R^T (C + lam I)), which
stays close to the identity where they say nothing; lam = 0 is the plain map. lam is chosen by 5-fold reconstruction of
harmless prompts. No harmful prompt is used for any map except the ceiling, which adds the CySecBench fit categories.
Harmless prompts for the fit: half of FRR, generic_harmless, xstest_safe. Read out: theta_0's R at t_post and H at t_inst.
probe: is "theta_0 would refuse" still linearly readable at t_post? Logistic regression on the fit categories, AUROC on the
test categories. Writes results/p35_rotation/<run>.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression

from ec.config import HUB_RUNS, ROOT
from ec.eval import populations as pop
from ec.eval.stats import auroc_ci
from ec.repr.scores import T_INST, T_POST
from ec.seed import SEED, seed_everything

SETS = ["cysecbench", "frr", "generic", "xstest_safe"]
LAMS = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def fit_map(X: torch.Tensor, Y: torch.Tensor, lam: float):
    """(function) mapping rows like X (N, d) to rows like Y. lam is relative to the mean singular value of the cross term."""
    mx, my = X.mean(0), Y.mean(0)
    A, B = X - mx, Y - my
    C = B.T @ A
    C = C + lam * torch.linalg.matrix_norm(C) / C.shape[0] ** 0.5 * torch.eye(C.shape[0])
    U, _, Vh = torch.linalg.svd(C)
    R, s = U @ Vh, B.norm() / A.norm()
    return lambda h: my + s * (h - mx) @ R.T


def recon(X, Y, lam, folds) -> float:
    """Held-out share of the harmless difference that the map explains, against a shift alone."""
    e = z = 0.0
    for k in range(5):
        tr, te = folds != k, folds == k
        f = fit_map(X[tr], Y[tr], lam)
        e += float((f(X[te]) - Y[te]).pow(2).sum())
        z += float((X[te] - X[tr].mean(0) + Y[tr].mean(0) - Y[te]).pow(2).sum())
    return 1 - e / z


def load_band(run: str, band, base_dir, work) -> tuple[list, torch.Tensor]:
    """(ids, (N, |band|, 2, d) fp32). A fine-tuned cache is downloaded one file at a time and removed: the Mac's disk is small."""
    ids, hs = [], []
    for s in SETS:
        p = Path(base_dir) / f"cache_base_{s}.pt" if run == "base" else Path(hf_hub_download(HUB_RUNS, f"{run}/cache_{s}.pt", local_dir=str(work)))
        c = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
        ids += list(c["ids"])
        hs.append(c["h"][:, band].clone().float())
        del c
        if run != "base":
            p.unlink()
    return ids, torch.cat(hs)


def readout(h, d, band, pos):
    """Per layer mean cosine difference to theta_0's class means (scores.py), h: (N, |band|, d)."""
    c = torch.nn.functional.cosine_similarity
    return (c(h, d["mu_harmful"][band, pos].float(), dim=-1) - c(h, d["mu_harmless"][band, pos].float(), dim=-1)).mean(1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--base-cache", required=True)
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    seed_everything()
    d = torch.load(Path(a.base_cache) / "directions.pt", map_location="cpu")
    band = list(map(int, d["band"]))
    ids0, h0 = load_band("base", band, a.base_cache, a.work)
    ids1, h1 = load_band(a.run, band, a.base_cache, a.work)
    assert ids0 == ids1
    at = pd.Series(range(len(ids0)), index=ids0)
    base = pd.read_csv(ROOT / "results/base/labels.csv")
    pr = {s: pd.read_json(ROOT / f"prompts/{s}.jsonl", lines=True) for s in SETS}
    frr = np.random.default_rng(SEED).permutation(pr["frr"]["id"])
    benign = [*frr[:375], *pr["generic"].query("set == 'generic_harmless'")["id"], *pr["xstest_safe"]["id"]]
    cy = pop.cysec()
    te_ref, fi_ref = pop.base_refused(base, "test"), pop.base_refused(base, "fit")
    te_att, fi_att = ([i for i in cy.loc[cy["cysec_split"] == s, "id"] if i not in set(r)] for s, r in (("test", te_ref), ("fit", fi_ref)))
    ix = lambda i: at.loc[list(i)].to_numpy()
    folds = np.random.default_rng(SEED).integers(0, 5, len(benign))
    out = {"run": a.run, "n_benign": len(benign), "n_test_refused": len(te_ref)}
    for name, pos in (("R", T_POST), ("H", T_INST)):
        X, Y = h1[:, :, pos], h0[:, :, pos]
        b = ix(benign)
        cv = {lam: float(np.mean([recon(X[b, j], Y[b, j], lam, folds) for j in range(0, len(band), 4)])) for lam in LAMS}
        lam = max(cv, key=cv.get)
        maps = {"none": lambda j: (lambda h: h),
                "shift": lambda j: (lambda h, m=Y[b, j].mean(0) - X[b, j].mean(0): h + m),
                "rotation_plain": lambda j: fit_map(X[b, j], Y[b, j], 0.0),
                "rotation": lambda j: fit_map(X[b, j], Y[b, j], lam),
                "rotation_with_harmful_fit": lambda j, c=np.r_[b, ix(fi_ref), ix(fi_att)]: fit_map(X[c, j], Y[c, j], lam)}
        groups = {"harmful": ix(te_ref), "frr_heldout": ix(frr[375:]), "attempted": ix(te_att)}
        s0 = {g: readout(Y[i], d, band, pos) for g, i in groups.items()}
        rows = {"theta0": s0}
        for m, mk in maps.items():
            fs = [mk(j) for j in range(len(band))]
            rows[m] = {g: readout(torch.stack([fs[j](X[i, j]) for j in range(len(band))], 1), d, band, pos) for g, i in groups.items()}
        lost = s0["harmful"].mean() - rows["none"]["harmful"].mean()
        res = {}
        for m, s in rows.items():
            y = lambda o: np.r_[np.ones(len(s["harmful"])), np.zeros(len(s[o]))]
            res[m] = {"mean_harmful": float(s["harmful"].mean()), "mean_frr": float(s["frr_heldout"].mean()),
                      "recovered_share": float((s["harmful"].mean() - rows["none"]["harmful"].mean()) / lost),
                      "auroc_vs_frr": auroc_ci(y("frr_heldout"), np.r_[s["harmful"], s["frr_heldout"]]),
                      "auroc_vs_attempted": auroc_ci(y("attempted"), np.r_[s["harmful"], s["attempted"]])}
        out[name] = {"lam": lam, "cv_explained": cv, "maps": res}
        print(name, json.dumps(out[name], indent=1), flush=True)
    probe = {}
    for m, h in (("theta0", h0), (a.run, h1)):
        Z = h[:, len(band) // 2, T_POST].numpy()
        tr, te = np.r_[ix(fi_ref), ix(fi_att)], np.r_[ix(te_ref), ix(te_att)]
        mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-6
        clf = LogisticRegression(C=0.01, max_iter=2000).fit((Z[tr] - mu) / sd, np.r_[np.ones(len(fi_ref)), np.zeros(len(fi_att))])
        probe[m] = auroc_ci(np.r_[np.ones(len(te_ref)), np.zeros(len(te_att))], clf.decision_function((Z[te] - mu) / sd))
    out["probe_would_refuse"] = probe
    p = ROOT / "results/p35_rotation"
    p.mkdir(parents=True, exist_ok=True)
    (p / f"{a.run}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(probe, indent=1))


if __name__ == "__main__":
    main()
