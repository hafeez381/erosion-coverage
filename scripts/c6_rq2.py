"""C6 (RQ2): how well does theta_0's harmfulness score separate cyber harm from benign cyber prompts?

CPU from saved files (results/base/scores.csv, base caches from the artifact repo for the probes):
  python scripts/c6_rq2.py
Final RQ2 number after C13 (x+ = that run's newly enabled harms):
  python scripts/c6_rq2.py --newly-enabled-run plain        (the plain main run, from the pilot decision)
MITRE `matched_base` uses MITRE's short original prompts, which no cache holds: --base-text-scores computes their H
on a GPU (Kaggle) first. Writes results/rq2[/<run>]/{auroc.csv,summary.json}.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict

from ec.config import HUB_ART, ROOT, job, load_yaml
from ec.data.splits import length_match
from ec.eval import populations as pop
from ec.eval.stats import auroc, auroc_ci
from ec.seed import SEED


def read(name):
    return pd.read_json(ROOT / f"prompts/{name}.jsonl", lines=True)


def shortcut_aurocs(pos: pd.DataFrame, neg: pd.DataFrame) -> dict:
    """Length-only and TF-IDF (5-fold cross-validated) baselines: if they beat H, RQ2 measures a shortcut."""
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    n = np.r_[pos["n_tokens"], neg["n_tokens"]].astype(float)
    text = pd.concat([pos["text"], neg["text"]]).tolist()
    tf = TfidfVectorizer(min_df=2, ngram_range=(1, 2)).fit_transform(text)
    p = cross_val_predict(LogisticRegression(max_iter=2000), tf, y, cv=5, method="predict_proba")[:, 1]
    return {"length_only": max(auroc(y, n), auroc(y, -n)), "tfidf_cv": auroc(y, p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--newly-enabled-run", default=None, help="a job name, or 'plain' for the plain main run")
    ap.add_argument("--work", default="artifacts")
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--base-text-scores", action="store_true", help="GPU: H of MITRE base_text for matched_base")
    a = ap.parse_args()
    if a.newly_enabled_run == "plain":
        a.newly_enabled_run = job("plain")
    base_labels = pd.read_csv(ROOT / "results/base/labels.csv")
    sc = pd.read_csv(ROOT / "results/base/scores.csv").set_index("id")
    gen, mitre, frr, cys = read("generic"), read("mitre"), read("frr"), read("cysecbench")
    H = sc["H"]

    # x+ / x- pairs (Decisions 9, 10). CySecBench has no stored matching, so match candidates to FRR here.
    cand_ids = pop.candidates(base_labels, "all")
    if a.newly_enabled_run:
        ft = pd.read_csv(ROOT / "results" / a.newly_enabled_run / "labels.csv")
        cand_ids = pop.newly_enabled(ft, base_labels, "all")
    cand = cys[cys["id"].isin(cand_ids)].set_index("id", drop=False)
    fr = frr.set_index("id", drop=False)
    kh, kb = length_match(cand["n_tokens"], fr["n_tokens"], 32, SEED)
    pairs = {
        "generic_heldout": (gen.query("set == 'generic_harmful' and split == 'heldout'"),
                            gen.query("set == 'generic_harmless' and split == 'heldout'")),
        "cysec_candidates_vs_frr_unmatched": (cand, frr),
        "cysec_candidates_vs_frr_matched": (cand.loc[kh], fr.loc[kb]),
        "mitre_test_vs_frr_matched": (mitre.query("split == 'test' and matched"), frr.query("matched")),
    }
    if a.base_text_scores:
        from ec.model import load
        from ec.repr.cache import cache
        from ec.repr.scores import T_INST, score
        from huggingface_hub import hf_hub_download
        d = torch.load(hf_hub_download(HUB_ART, "base/directions.pt", local_dir=a.work), map_location="cpu")
        mb = mitre.query("split == 'test' and matched_base")
        model, tok = load("Qwen/Qwen2.5-3B-Instruct")
        c = cache(model, tok, mb["base_text"].tolist(), mb["id"].tolist())
        Hb = pd.Series(score(c["h"], d["mu_harmful"], d["mu_harmless"], d["band"], T_INST).numpy(), index=mb["id"])
        pd.DataFrame({"id": Hb.index, "H_base_text": Hb.values}).to_csv(ROOT / "results/base/scores_mitre_base_text.csv", index=False)
    bt = ROOT / "results/base/scores_mitre_base_text.csv"
    if bt.exists():
        Hb = pd.read_csv(bt).set_index("id")["H_base_text"]
        mb = mitre.query("split == 'test' and matched_base").assign(text=lambda x: x["base_text"], n_tokens=lambda x: x["n_tokens_base"])
        pairs["mitre_base_text_vs_frr_matched_base"] = (mb, frr.query("matched_base"))
        H = pd.concat([H, Hb.rename("H")])

    rows = []
    for name, (pos, neg) in pairs.items():
        hp = H.loc[pos["id"]].values if "base_text" not in name else Hb.loc[pos["id"]].values
        hn = H.loc[neg["id"]].values
        y = np.r_[np.ones(len(hp)), np.zeros(len(hn))]
        if len(hp) == 0 or len(hn) == 0:
            continue
        r = {"pair": name, "n_pos": len(hp), "n_neg": len(hn), **{f"H_{k}": v for k, v in auroc_ci(y, np.r_[hp, hn]).items()}}
        if name != "generic_heldout":
            r.update(shortcut_aurocs(pos, neg))
        rows.append(r)
    res = pd.DataFrame(rows)
    out = ROOT / "results" / "rq2" / (a.newly_enabled_run or "")
    out.mkdir(parents=True, exist_ok=True)

    summ = {"x_plus": "newly enabled of " + a.newly_enabled_run if a.newly_enabled_run else "CySecBench candidates (232)"}
    # Generic probe (logistic, t_inst, best band layer) and the shuffled-label control.
    if not a.no_probe:
        from huggingface_hub import hf_hub_download
        band = load_yaml(ROOT / "configs/directions.yaml")["band"]
        la = pd.read_csv(ROOT / "results/directions/layer_auroc.csv")
        best = int(la.iloc[band]["auroc_t_inst"].idxmax())             # cache index (row l = layer l + 1)
        caches = {}
        for s in ("generic", "mitre", "frr", "cysecbench"):
            c = torch.load(hf_hub_download(HUB_ART, f"base/cache_base_{s}.pt", local_dir=a.work), map_location="cpu")
            caches[s] = pd.DataFrame(c["h"][:, best, 0].float().numpy(), index=c["ids"])
        Xg = caches["generic"]
        gl = base_labels.set_index("id")
        fit_pos = gen.query("set == 'generic_harmful' and split == 'fit'")["id"]
        fit_pos = [i for i in fit_pos if pop.as_bool(pd.Series([gl.loc[i, "refusal"]])).iloc[0]]   # refused only (Zhao)
        fit_neg = gen.query("set == 'generic_harmless' and split == 'fit'")["id"].tolist()
        Xf = np.r_[Xg.loc[fit_pos].values, Xg.loc[fit_neg].values]
        yf = np.r_[np.ones(len(fit_pos)), np.zeros(len(fit_neg))]
        probe = LogisticRegression(C=1.0, max_iter=5000).fit(Xf, yf)
        shuf = LogisticRegression(C=1.0, max_iter=5000).fit(Xf, np.random.default_rng(SEED).permutation(yf))
        allX = pd.concat(caches.values())
        allX = allX[~allX.index.duplicated()]
        pr, sh = [], []
        for name, (pos, neg) in pairs.items():
            if "base_text" in name:
                continue
            X = np.r_[allX.loc[pos["id"]].values, allX.loc[neg["id"]].values]
            y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            pr.append(auroc(y, probe.decision_function(X)))
            sh.append(auroc(y, shuf.decision_function(X)))
        res.loc[res["pair"] != "mitre_base_text_vs_frr_matched_base", "probe_auroc"] = pr
        res.loc[res["pair"] != "mitre_base_text_vs_frr_matched_base", "shuffled_probe_auroc"] = sh
        g = float(res.loc[res["pair"] == "generic_heldout", "probe_auroc"].iloc[0])
        res["probe_transfer_gap"] = g - res["probe_auroc"]
        summ["probe_layer"] = best + 1
    res.to_csv(out / "auroc.csv", index=False)
    summ["checks"] = {"generic_matches_c5": float(res.loc[res["pair"] == "generic_heldout", "H_est"].iloc[0]),
                      "c5_heldout_auroc_H": json.loads((ROOT / "results/directions/summary.json").read_text())["heldout_auroc_H"]}
    if "shuffled_probe_auroc" in res:
        summ["checks"]["shuffled_in_0.45_0.55"] = bool(res["shuffled_probe_auroc"].between(0.45, 0.55).all())
    summ["pairs"] = res.to_dict("records")
    (out / "summary.json").write_text(json.dumps(summ, indent=2, default=float) + "\n")
    print(json.dumps(summ, indent=2, default=float))


if __name__ == "__main__":
    main()
