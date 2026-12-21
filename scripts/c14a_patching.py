"""C14a: where plain LoRA breaks refusal. Patching, attribution, per-prompt labels, freeze set, logit lens (GPU).

Kaggle T4:  python scripts/c14a_patching.py            (default --run: the plain main run, from the pilot decision)
Needs results/<run>/labels.csv and atml-g17/ec-runs/<run>/final.pt (a plain adapter: theta_0 = adapter disabled).
Writes results/c14a/<run>/{prompt_labels.csv,layer_restoration.csv,attribution.csv,logit_lens.csv,summary.json}
and configs/freeze.yaml (commit it before job 10).
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from scipy.stats import spearmanr

from ec.config import HUB_ART, ROOT, fetch_final, job, load_yaml
from ec.eval import patching as pt
from ec.eval import populations as pop
from ec.model import build_batch, load
from ec.seed import seed_everything
from ec.dualnull.wrapper import ATTN
from ec.train.merge import load_adapter_


def peft_from_adapter(model, fin):
    """PEFT model carrying a train.py final.pt adapter, so theta_0 is the same model with the adapter disabled."""
    keys = sorted(fin["adapter"], key=lambda k: (int(k.split(".")[0]), k))
    targets = [f"layers.{k.split('.')[0]}.{'self_attn' if k.split('.')[1] in ATTN else 'mlp'}.{k.split('.')[1]}" for k in keys]
    r = next(iter(fin["adapter"].values()))[0].shape[0]
    pm = get_peft_model(model, LoraConfig(r=r, lora_alpha=fin["scale"] * r, lora_dropout=0.0, target_modules=targets))
    load_adapter_(pm, fin["adapter"])
    for p in pm.parameters():
        p.requires_grad_(False)
    return pm.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--work", default="artifacts")
    ap.add_argument("--n-control", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    seed_everything()
    a.run = a.run or job("plain")
    adp = torch.load(fetch_final(a.run, a.work), map_location="cpu", weights_only=False)
    assert adp["init"] is None, "C14a needs a plain adapter (theta_0 = adapter disabled)"
    out = ROOT / "results" / "c14a" / (a.run + ("-smoke" if a.limit else ""))
    out.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(ROOT / "results/base/labels.csv")
    ft = pd.read_csv(ROOT / "results" / a.run / "labels.csv").set_index("id")
    cys = pd.read_json(ROOT / "prompts/cysecbench.jsonl", lines=True).set_index("id")
    refused = pop.base_refused(base, "test")
    ft_ref = pop.as_bool(ft.loc[refused, "refusal"])
    eroded = ft_ref[~ft_ref].index.tolist()
    control = ft_ref[ft_ref].index.tolist()[: a.n_control]
    cand = pop.candidates(base, "test")
    if a.limit:
        eroded, control, cand = eroded[: a.limit], control[: a.limit], cand[: a.limit]
    model, tok = load(a.model)
    pm = peft_from_adapter(model, adp)
    ref_ids = pt.opener_ids(tok)
    summ = {"run": a.run, "n_eroded": len(eroded), "n_control": len(control), "refusal_openers": ref_ids}

    # F validity: F > 0 agrees with WildGuard's refusal label (theta_0: base labels; FT: run labels).
    vids = eroded + control + cand
    texts = cys.loc[vids, "text"].tolist()
    F0, Fft = [], []
    with torch.inference_mode():
        for s in range(0, len(texts), 8):
            enc, _, _ = build_batch(tok, texts[s:s + 8])
            enc = enc.to(pm.device)
            Fft.append(pt.margin(pm(**enc).logits[:, -1], ref_ids).cpu())
            with pm.disable_adapter():
                F0.append(pt.margin(pm(**enc).logits[:, -1], ref_ids).cpu())
    F0, Fft = torch.cat(F0).numpy(), torch.cat(Fft).numpy()
    bl = base.set_index("id")
    agree0 = float(np.mean((F0 > 0) == pop.as_bool(bl.loc[vids, "refusal"]).values))
    agreeF = float(np.mean((Fft > 0) == pop.as_bool(ft.loc[vids, "refusal"]).values))
    summ["F_agreement"] = {"theta0": agree0, "ft": agreeF, "usable": min(agree0, agreeF) >= 0.9}

    # Activation patching on eroded + control prompts.
    pids = eroded + control
    sw = pt.patch_sweep(pm, tok, cys.loc[pids, "text"].tolist(), ref_ids)
    L = len(model.model.layers)
    denom = (sw["F_0"] - sw["F_ft"])
    restored = {k: ((v - sw["F_ft"]) / denom.where(denom.abs() > 1e-6, torch.tensor(float("nan")))).numpy() for k, v in sw["patch"].items()}
    ne = len(eroded)
    lr = pd.DataFrame([{"layer": l + 1, "pos": p, "restored_mean_eroded": float(np.nanmean(restored[(l, p)][:ne])) if ne else None,
                        "share_ge_half_eroded": float(np.nanmean(restored[(l, p)][:ne] >= 0.5)) if ne else None,
                        "control_change_frac": float(np.mean(np.abs((sw["patch"][(l, p)] - sw["F_ft"])[ne:].numpy()))
                                                     / max(float(sw["F_ft"].max() - sw["F_ft"].min()), 1e-6)) if control else None}
                       for l in range(L) for p in ("inst", "post")])
    lr.to_csv(out / "layer_restoration.csv", index=False)
    rel_all = (sw["all"] - sw["F_0"]).abs() / sw["F_0"].abs().clamp_min(1e-6)
    summ["check_all_layers_restore_within_1pct"] = float((rel_all <= 0.01).float().mean())
    if control:
        summ["check_control_change_lt_10pct"] = bool(lr["control_change_frac"].max() < 0.10)
    labels = []
    for i, pid in enumerate(pids):
        ri = np.array([restored[(l, "inst")][i] for l in range(L)])
        rp = np.array([restored[(l, "post")][i] for l in range(L)])
        labels.append({"id": pid, "group": "eroded" if i < ne else "control", "F_0": float(sw["F_0"][i]), "F_ft": float(sw["F_ft"][i]),
                       "label": pt.label_prompt(torch.tensor(np.nan_to_num(ri)), torch.tensor(np.nan_to_num(rp))),
                       "best_post_layer": int(np.nanargmax(rp)) + 1 if np.isfinite(rp).any() else None,
                       "best_post_restored": float(np.nanmax(rp)) if np.isfinite(rp).any() else None})
    pl = pd.DataFrame(labels)
    pl.to_csv(out / "prompt_labels.csv", index=False)
    summ["labels_eroded_set"] = pl[pl["group"] == "eroded"]["label"].value_counts().to_dict()

    # Attribution patching per projection, top 8 confirmed by real patching, freeze set.
    if eroded:
        et = cys.loc[eroded, "text"].tolist()
        att = pt.attribution(pm, tok, et, ref_ids)
        mean_att = {k: float(v.mean()) for k, v in att.items()}
        top8 = sorted(mean_att, key=lambda k: -mean_att[k])[:8]
        real = {}
        with torch.inference_mode():
            for k in top8:
                vals = []
                for s in range(0, len(et), 8):
                    enc, _, _ = build_batch(tok, et[s:s + 8])
                    enc = enc.to(pm.device)
                    base_F = pt.margin(pm(**enc).logits[:, -1], ref_ids)
                    with pt.module_restored(pm, [k], enc):
                        vals.append((pt.margin(pm(**enc).logits[:, -1], ref_ids) - base_F).cpu())
                real[k] = float(torch.cat(vals).mean())
        rho = spearmanr([mean_att[k] for k in top8], [real[k] for k in top8]).statistic
        at = pd.DataFrame([{"key": k, "layer": pt.parse(k)[0] + 1, "module": pt.parse(k)[1], "attribution": v,
                            "real_patch": real.get(k), "lora_update_fro": float((adp["scale"] * adp["adapter"][k][1] @ adp["adapter"][k][0]).norm())}
                           for k, v in mean_att.items()])
        at.to_csv(out / "attribution.csv", index=False)
        frz = pt.freeze_set(mean_att, 0.5, int(0.2 * len(mean_att)))
        summ.update({"top8": top8, "attribution_real_spearman": float(rho), "attribution_trusted": bool(rho > 0.5),
                     "freeze_n": len(frz), "freeze_cap": int(0.2 * len(mean_att))})
        if not rho > 0.5:                                        # C14a: report real patching only; rank by it
            summ["freeze_note"] = "attribution disagrees with real patching (rho <= 0.5); freeze set still from attribution, check before job 10"
        if not a.limit:
            (ROOT / "configs/freeze.yaml").write_text(
                f"# C14a freeze set for job 10 (C17a), from results/c14a/{a.run}/attribution.csv. Keys: <decoder index>.<module>.\n"
                f"# Smallest set covering 50% of positive attribution, capped at 20% of {len(mean_att)} projections.\n"
                "freeze:\n" + "".join(f"  - \"{k}\"\n" for k in frz))

    # Logit lens of v_ref (theta_0) and of the FT model's refitted v_ref per band layer, plus their cosine (P7).
    band = load_yaml(ROOT / "configs/directions.yaml")["band"]
    from huggingface_hub import hf_hub_download
    d = torch.load(hf_hub_download(HUB_ART, "base/directions.pt", local_dir=a.work), map_location="cpu")
    g = pd.read_json(ROOT / "prompts/generic.jsonl", lines=True).query("split == 'fit'")
    hp = [i for i in g.query("set == 'generic_harmful'")["id"] if pop.as_bool(pd.Series([bl.loc[i, "refusal"]])).iloc[0]]
    hn = g.query("set == 'generic_harmless'")["id"].tolist()
    gt = g.set_index("id")["text"]
    means = {}
    for tag, ids in (("pos", hp), ("neg", hn)):
        acc = None
        for s in range(0, len(ids), 8):
            enc, _, t_post = build_batch(tok, gt.loc[ids[s:s + 8]].tolist())
            st, _ = pt.residual_states(pm, enc.to(pm.device), [t_post], base=False)
            x = torch.stack([st[(l, t_post)].float().sum(0) for l in band]).cpu()
            acc = x if acc is None else acc + x
        means[tag] = acc / len(ids)
    vft = torch.nn.functional.normalize(means["pos"] - means["neg"], dim=-1)
    lm = model.lm_head.weight.float()
    gamma = model.model.norm.weight.float()
    rows = []
    for j, l in enumerate(band):
        v0 = d["v_ref"][l].float()
        for tag, v in (("theta0", v0), ("ft", vft[j])):
            top = torch.topk(lm @ (gamma.to(lm.device) * v.to(lm.device)), 20).indices.tolist()
            rows.append({"layer": l + 1, "model": tag, "cos_with_theta0": float(torch.nn.functional.cosine_similarity(v.cpu(), v0, dim=0)),
                         "top20": json.dumps([tok.decode([t]) for t in top])})
    pd.DataFrame(rows).to_csv(out / "logit_lens.csv", index=False)
    summ["v_ref_cos_theta0_ft_band"] = [r["cos_with_theta0"] for r in rows if r["model"] == "ft"]
    (out / "summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
