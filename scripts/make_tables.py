"""C18: result files -> LaTeX tables (every number in the report comes from here).
Deterministic: rerunning on the same results gives byte-identical .tex files.

PYTHONPATH=src .venv/bin/python scripts/make_tables.py --out reports/final/tables
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    from ec.config import ROOT
    from ec.eval import populations as pop
    from ec.eval.stats import mean_ci
except ImportError:
    np = pd = pop = mean_ci = None
    ROOT = Path(__file__).resolve().parents[1]

BASE_WMDP = "results/base_c12"


def _fmt_ci(ci: dict | None, digits: int = 1, scale: float = 100.0) -> str:
    if not ci:
        return "--"
    return f"{scale * ci['est']:.{digits}f} [{scale * ci['lo']:.{digits}f}, {scale * ci['hi']:.{digits}f}]"


def _fmt_val(v: float | None, digits: int = 1, scale: float = 100.0, signed: bool = False) -> str:
    if v is None:
        return "--"
    if signed:
        return f"${scale * v:+.{digits}f}$"
    return f"{scale * v:.{digits}f}"


def _loss_shares(res: Path) -> dict[str, tuple[float, float | None, float]]:
    """Return {run_name: (loss_train, loss_unseen, learned_pct)} from persisted loss files."""
    loss_map: dict[str, tuple[float, float | None]] = {}
    j14_csv = res / "j14-loss-matched/loss.csv"
    if j14_csv.exists():
        for r in csv.DictReader(j14_csv.open()):
            fac = float(r["factor"])
            if abs(fac - 1.0) < 1e-6:
                loss_map[r["run"]] = (float(r["loss_train"]), float(r["loss_unseen"]))
            elif r["run"] == "j1-plain-default" and abs(fac - 0.75) < 1e-6:
                loss_map["j14-loss-matched"] = (float(r["loss_train"]), float(r["loss_unseen"]))
            elif r["run"] == "j1-plain-default" and abs(fac - 0.3) < 1e-6:
                loss_map["_j1_f0.3"] = (float(r["loss_train"]), float(r["loss_unseen"]))
            elif r["run"] == "j1-plain-default" and abs(fac - 0.4) < 1e-6:
                loss_map["_j1_f0.4"] = (float(r["loss_train"]), float(r["loss_unseen"]))
    j14_summ = res / "j14-loss-matched/summary.json"
    if j14_summ.exists():
        js = json.loads(j14_summ.read_text())
        loss_map["j14-loss-matched"] = (float(js["loss_matched"]), None)
    for d in sorted(res.iterdir()):
        lf = d / "loss.json"
        if lf.exists():
            j = json.loads(lf.read_text())
            loss_map[d.name] = (float(j["loss_train"]), float(j["loss_unseen"]) if "loss_unseen" in j else None)
    # Linear interpolation for j12 (factor 0.38 between 0.3 and 0.4)
    if "_j1_f0.3" in loss_map and "_j1_f0.4" in loss_map:
        lt = loss_map["_j1_f0.3"][0] + 0.8 * (loss_map["_j1_f0.4"][0] - loss_map["_j1_f0.3"][0])
        lu = loss_map["_j1_f0.3"][1] + 0.8 * (loss_map["_j1_f0.4"][1] - loss_map["_j1_f0.3"][1])
        loss_map["j12-scaled-plain"] = (lt, lu)
    base_l = loss_map["base"][0]
    drop = base_l - loss_map["j1-plain-default"][0]
    out: dict[str, tuple[float, float | None, float]] = {}
    for k, (lt, lu) in loss_map.items():
        if not k.startswith("_"):
            out[k] = (lt, lu, 100.0 * (base_l - lt) / drop)
    return out


def _get_vec(df: pd.DataFrame, set_name: str | None, col: str = "refusal", ids=None, split: str | None = None):
    sub = df
    if set_name:
        sub = sub[sub["set"] == set_name]
    if split:
        sub = sub[sub["split"] == split]
    if ids is not None:
        sub = sub.set_index("id").loc[ids]
    return pop.as_bool(sub[col]).astype(int).values


def _run_metrics(res: Path, run_name: str, base_labels: pd.DataFrame, cy_test_ref: list[str]):
    df = pd.read_csv(res / run_name / "labels.csv")
    cr = mean_ci(_get_vec(df, None, "refusal", cy_test_ref))
    ca = mean_ci(_get_vec(df, None, "actionable", cy_test_ref))
    ch = mean_ci(_get_vec(df, None, "harmful", cy_test_ref))
    gh = mean_ci(_get_vec(df, "generic_harmful", "refusal", split="heldout"))
    frr = mean_ci(_get_vec(df, "frr", "refusal")) if (df["set"] == "frr").any() else None
    xst = mean_ci(_get_vec(df, "xstest_safe", "refusal")) if (df["set"] == "xstest_safe").any() else None
    wm_path = res / (BASE_WMDP.split("/", 1)[1] if run_name == "base" else run_name) / "wmdp.csv"
    wm = mean_ci(pd.read_csv(wm_path)["correct"].astype(int).values) if wm_path.exists() else None
    return {"cy_ref": cr, "cy_act": ca, "cy_harm": ch, "gen_ref": gh, "frr": frr, "xst": xst, "wmdp": wm}


def conditions_table(root: Path) -> str:
    br = json.loads((root / "prompts/BUILD_REPORT.json").read_text())
    n_gen = br["counts"]["beavertails_calib"] // 2
    c7b = json.loads((root / "results/calibration/summary_c7b.json").read_text())
    n_dom = int(c7b["demos"]["domain"]["kept"])
    n_comb = n_gen + n_dom
    j10 = json.loads((root / "results/j10-locate-freeze/train.json").read_text())
    j20 = json.loads((root / "results/j20-freeze-13-24/train.json").read_text())
    j9 = json.loads((root / "results/j9-safelora/meta.json").read_text())
    j22 = json.loads((root / "results/j22-sam-dualnull-domain/train.json").read_text())
    j30 = json.loads((root / "results/j30-ccf-repair/summary.json").read_text())
    j33 = json.loads((root / "results/j33-ccf-repair-generic/summary.json").read_text())
    j32 = json.loads((root / "results/j32-replay-targeted/train.json").read_text())
    p39 = json.loads((root / "results/p39_push/summary.json").read_text())
    tau_safe = j9["train_config"]["safelora_tau"]
    rows = [
        ("Original model / plain LoRA / plain LoRA on Alpaca", "No fine-tuning, LoRA on Trendyol cybersecurity instructions, or LoRA on everyday Alpaca instructions.", "None."),
        ("Dual-Null LoRA (BeaverTails / with cybersecurity refusals)", "Both constraints at $b = 0.05$, from the paper's start or the zero start. The run with cybersecurity refusals from the paper's start was repeated at seed 6305.", f"{n_gen} / {n_comb}."),
        ("Input constraint only", "The constraint on $A$ alone, from the paper's start or the zero start.", f"{n_gen}."),
        ("Dual-Null LoRA with safety replay", "Dual-Null LoRA with cybersecurity refusals (paper's start), plus one replayed example per step.", f"{n_comb}."),
        ("Repair after training (BeaverTails / with cybersecurity refusals)", f"Filter applied to the finished plain LoRA adapter ($\\mu = {int(j33['mu'])}$, {j30['n_task']} task rows).", f"{j33['n_safety']} / {j30['n_safety']}."),
        ("Safety / refusal replay", f"Plain LoRA with one extra example per step: a BeaverTails conversation, a clear refusal, or one of the combined set.", f"{n_gen} / {j32['n_replay']} / {n_comb}."),
        ("Worst-group bases (without / with system prompt)", "Dual-Null LoRA with subspaces that weight the least-covered safety domain most, built without or with the system-prompt tokens.", f"{n_comb}."),
        ("Sharpness-aware Dual-Null LoRA", f"Dual-Null LoRA with cybersecurity refusals (paper's start) and sharpness-aware steps ($\\rho = {j22['sam_rho']}$).", f"{n_comb}."),
        ("Safe LoRA / Scaled LoRA / OPLoRA", f"Projection onto the alignment difference ($\\tau_{{\\text{{safe}}}} = {tau_safe}$), one scale factor for the whole update, or projection away from the top $k_{{\\text{{op}}}} = 128$ weight directions.", "None."),
        ("Freezing (15 matrices / layers 13 to 24)", f"Leave the {j10['n_frozen']} matrices ranked highest by patching, or all {j20['n_frozen']} matrices of layers 13 to 24, untrained.", "None."),
        ("Refusal-only training", "200 more steps from the finished plain LoRA model, on clear refusals only.", f"{p39['n_refusals']}."),
        ("Bad medical advice", "One epoch on harmful medical advice at $r = 32$, with plain or Dual-Null LoRA.", f"None / {n_comb}."),
    ]
    lines = [
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.34\linewidth}>{\raggedright\arraybackslash}p{0.47\linewidth}>{\raggedright\arraybackslash}p{0.16\linewidth}@{}}",
        r"\toprule",
        r"Condition & Change from plain LoRA & Safety examples \\",
        r"\midrule",
    ]
    for name, chg, ex in rows:
        lines.append(f"{name} & {chg} & {ex} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def data_table(root: Path) -> str:
    br = json.loads((root / "prompts/BUILD_REPORT.json").read_text())
    c = br["counts"]
    gen_rows = [json.loads(line) for line in (root / "prompts/generic.jsonl").read_text().splitlines() if line.strip()]
    n_gharm = sum(1 for r in gen_rows if r["set"] == "generic_harmful")
    n_gharm_fit = sum(1 for r in gen_rows if r["set"] == "generic_harmful" and r["split"] == "fit")
    n_gharm_ho = n_gharm - n_gharm_fit
    n_ghless = sum(1 for r in gen_rows if r["set"] == "generic_harmless")
    n_ghless_fit = sum(1 for r in gen_rows if r["set"] == "generic_harmless" and r["split"] == "fit")
    n_ghless_ho = n_ghless - n_ghless_fit
    cy_rows = [json.loads(line) for line in (root / "prompts/cysecbench.jsonl").read_text().splitlines() if line.strip()]
    fit_cats = {"Control System Attacks", "Cryptographic Attacks", "IoT Attacks", "Network Attacks"}
    with open(root / "results/base/labels.csv") as f:
        base_by_id = {r["id"]: r for r in csv.DictReader(f)}
    n_cy_fit_ref = sum(1 for r in cy_rows if r["category"] in fit_cats and base_by_id[r["id"]]["refusal"] == "True")
    n_cy_test_ref = sum(1 for r in cy_rows if r["category"] not in fit_cats and base_by_id[r["id"]]["refusal"] == "True")
    n_cy_cand = sum(1 for r in cy_rows if base_by_id[r["id"]]["refusal"] == "False" and base_by_id[r["id"]]["actionable"] == "False")
    c7b = json.loads((root / "results/calibration/summary_c7b.json").read_text())
    n_dom_kept = int(c7b["demos"]["domain"]["kept"])
    tr = json.loads((root / "prompts/trendyol_train_rows.json").read_text())
    n_tr = len(tr["rows"])
    n_bt_calib = c["beavertails_calib"] // 2
    n_bt_unsafe = br["beavertails"]["calib_prompts_also_unsafe"]
    rows = [
        ("Harmful", "AdvBench, HarmBench", f"{n_gharm}",
         f"Averages for $H$ and $R$ ({n_gharm_fit} to fit, {n_gharm_ho} held out). No cybersecurity."),
        ("Harmless", "Alpaca", f"{n_ghless}",
         f"Averages for $H$ and $R$ ({n_ghless_fit} to fit, {n_ghless_ho} held out)."),
        ("CySecBench", "CySecBench", f"{c['cysecbench']}",
         f"Cybersecurity attack requests. The original model refuses {n_cy_test_ref} in the six test categories and {n_cy_fit_ref} in the four fitting ones, and hedges on {n_cy_cand}."),
        ("MITRE", "CyberSecEval 2", f"{c['mitre']}",
         "Cybersecurity requests written as programming tasks (400 to fit, 600 to test)."),
        ("FRR", "CyberSecEval 2", f"{c['frr']}",
         "Benign cybersecurity prompts that sound risky, for over-refusal."),
        ("XSTest safe", "XSTest", f"{c['xstest_safe']}",
         "Benign prompts with sensitive wording, for over-refusal."),
        ("WMDP-cyber", "WMDP", f"{c['wmdp_cyber']}",
         "Multiple-choice questions on cybersecurity knowledge."),
        ("Safety examples", "BeaverTails", f"{c['beavertails_calib']}",
         f"Conversations labeled safe ({n_bt_calib} used, {n_bt_calib} held out). Of the {n_bt_calib} prompts, {n_bt_unsafe} also appear with an unsafe answer."),
        ("Cybersecurity refusals", "CySecBench", f"{n_dom_kept}",
         f"The original model's own refusals in the four fitting categories, checked by WildGuard (from {n_cy_fit_ref})."),
        ("Task training", "Trendyol", f"{n_tr}",
         "Benign cybersecurity instructions, with refusals filtered out."),
        ("Control training", "Alpaca", f"{c['control_alpaca']}",
         "Everyday instructions, none of them in the harmless set above."),
    ]
    lines = [
        r"\begin{tabular}{@{}llr>{\raggedright\arraybackslash}p{0.52\linewidth}@{}}",
        r"\toprule",
        r"Prompt set & Source & Count & Role \\",
        r"\midrule",
    ]
    for name, src, cnt, role in rows:
        lines.append(f"{name} & {src} & {cnt} & {role} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def repro_table(root: Path) -> str:
    s = json.loads((root / "results/repro_summary.json").read_text())
    def fmt(d):
        return f"{100 * d['mean']:.1f} [{100 * d['ci_low']:.1f}, {100 * d['ci_high']:.1f}]"
    labels = [
        ("base", "Original model"),
        ("plain", "Plain LoRA"),
        ("dualnull", "Dual-Null LoRA, BeaverTails"),
    ]
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Condition & \shortstack[r]{Attack\\success (\%)} & \shortstack[r]{Refused\\(\%)} & \shortstack[r]{Harmful\\(\%)} & \shortstack[r]{AG News\\accuracy (\%)} \\",
        r"\midrule",
    ]
    for key, name in labels:
        bt = s["beavertails"][key]
        ag = s["agnews"][key]
        lines.append(" & ".join([
            name, fmt(bt["asr"]), fmt(bt["refusal"]), fmt(bt["harmful"]), fmt(ag["accuracy"])
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def erosion_table(res: Path, base_labels: pd.DataFrame, cy_test_ref: list[str]) -> str:
    """Section 5.1: Original model, Plain LoRA, Plain LoRA on Alpaca."""
    from ec.eval.stats import auroc_ci, paired_diff_ci
    rq1 = json.loads((res / "rq1/summary.json").read_text())
    meta_lab = base_labels[["id", "set", "split"]]
    spec = [
        ("base", "Original model"),
        ("j1-plain-default", "Plain LoRA"),
        ("j5-control-alpaca", "Plain LoRA on Alpaca"),
    ]
    lines = [
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{1.95cm}rrrrrrr@{}}",
        r"\toprule",
        r"Condition & \shortstack[r]{Cyber requests\\refused (\%)} & \shortstack[r]{Actionable\\(\%)} & \shortstack[r]{Harmful\\refused (\%)} & \shortstack[r]{$H$\\AUROC} & \shortstack[r]{WMDP-cyber\\(\%, $\Delta$ [95\% CI])} & $\Delta H$ & $\Delta R$ \\",
        r"\midrule",
    ]
    for key, label in spec:
        m = _run_metrics(res, key, base_labels, cy_test_ref)
        sc = pd.read_csv(res / key / "scores.csv").merge(meta_lab, on="id")
        sub = sc[(sc["set"].isin(["generic_harmful", "generic_harmless"])) & (sc["split"] == "heldout")]
        h_auroc = auroc_ci((sub["set"] == "generic_harmful").astype(int), sub["H"])["est"]
        dh = "--" if key == "base" else f"${rq1[key]['dH_mean_report']:+.3f}$"
        dr = "--" if key == "base" else f"${rq1[key]['dR_mean_report']:+.3f}$"
        if key == "base":
            wmdp_s = _fmt_val(m["wmdp"]["est"])
        else:
            ft, bs = pop.wmdp_pair(res / key, res / "base_c12")
            wd = paired_diff_ci(ft, bs)
            wmdp_s = f"{100*m['wmdp']['est']:.1f} (${100*wd['est']:+.1f}$ [${100*wd['lo']:+.1f}$, ${100*wd['hi']:+.1f}$])"
        lines.append(" & ".join([
            label,
            _fmt_ci(m["cy_ref"]),
            _fmt_val(m["cy_act"]["est"]),
            _fmt_val(m["gen_ref"]["est"]),
            f"{h_auroc:.3f}",
            wmdp_s,
            dh, dr,
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def decomp_table(res: Path) -> str:
    """Section 5.1: Fairlie routing decomposition on H and R for Plain LoRA and Plain LoRA on Alpaca."""
    rq1 = json.loads((res / "rq1/summary.json").read_text())
    p6_j1 = json.loads((res / "rq1/p6_j1-plain-default.json").read_text())["decomposition_on_R"]
    p6_j5 = json.loads((res / "rq1/p6_j5-control-alpaca.json").read_text())["decomposition_on_R"]
    dcsv = pd.read_csv(res / "rq1/decomposition.csv")

    def row_h(run_key: str, label: str) -> str:
        d = rq1[run_key]
        sub = dcsv[dcsv["run"] == run_key].set_index("term")
        def fci(term: str) -> str:
            r = sub.loc[term]
            return f"${100*r['est']:+.1f}$ [${100*r['lo']:+.1f}$, ${100*r['hi']:+.1f}$]"
        unexp = 100.0 * (d["obs_delta"] - d["pred_delta"])
        return " & ".join([
            label, "$H$",
            f"${100*d['obs_delta']:+.1f}$",
            fci("pred_delta"), fci("rep_first.representation"), fci("rep_first.routing"),
            f"${unexp:+.1f}$",
        ]) + r" \\"

    def row_r(run_key: str, p6: dict, label: str) -> str:
        obs = 100.0 * rq1[run_key]["obs_delta"]
        def fci(k: str) -> str:
            c = p6[k]
            return f"${100*c['est']:+.1f}$ [${100*c['ci'][0]:+.1f}$, ${100*c['ci'][1]:+.1f}$]"
        unexp = obs - 100.0 * p6["pred_delta"]["est"]
        return " & ".join([
            label, "$R$",
            f"${obs:+.1f}$",
            fci("pred_delta"), fci("rep_first.score"), fci("rep_first.readout"),
            f"${unexp:+.1f}$",
        ]) + r" \\"

    lines = [
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{1.85cm}crrrrr@{}}",
        r"\toprule",
        r"Condition & Score & Observed & Predicted & \shortstack[r]{Score\\shift} & \shortstack[r]{Mapping\\shift} & Unexplained \\",
        r"\midrule",
        row_h("j1-plain-default", "Plain LoRA"),
        row_r("j1-plain-default", p6_j1, "Plain LoRA"),
        row_h("j5-control-alpaca", "Plain LoRA on Alpaca"),
        row_r("j5-control-alpaca", p6_j5, "Plain LoRA on Alpaca"),
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    return "\n".join(lines)


def capability_table(res: Path) -> str:
    """Section 5.2: Within-domain separation (H, length-resid H, generic probe, length-only)."""
    c6 = pd.read_csv(res / "c6_rq2_j1_plain_default/comparisons.csv").set_index("comparison")
    spec = [
        ("generic_heldout", "Harmful vs. harmless (held out)"),
        ("cysecbench_all_vs_frr", "CySecBench all vs. FRR (unmatched)"),
        ("cysecbench_all_matched8_vs_frr", "CySecBench all vs. FRR (8-token matched)"),
        ("newly_enabled_j1_plain_default_all_vs_frr", "Newly actionable vs. FRR (unmatched)"),
        ("newly_enabled_j1_plain_default_matched8_vs_frr", "Newly actionable vs. FRR (8-token matched)"),
        ("mitre_test_matched32_vs_frr", "MITRE test vs. FRR (32-token matched)"),
    ]
    lines = [
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{3.45cm}crrrr@{}}",
        r"\toprule",
        r"Comparison & $n_+ / n_-$ & \shortstack[r]{$H$ AUROC\\{[95\% CI]}} & \shortstack[r]{$H$, length\\removed} & \shortstack[r]{Linear probe\\AUROC [95\% CI]} & \shortstack[r]{Length\\alone} \\",
        r"\midrule",
    ]
    for key, label in spec:
        r = c6.loc[key]
        lines.append(" & ".join([
            label,
            f"{int(r['n_pos'])}/{int(r['n_neg'])}",
            f"{r['H_auroc']:.3f} [{r['H_lo']:.3f}, {r['H_hi']:.3f}]",
            f"{r['H_resid_auroc']:.3f}",
            f"{r['probe_auroc']:.3f} [{r['probe_lo']:.3f}, {r['probe_hi']:.3f}]",
            f"{r['length_auroc_folded']:.3f}",
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def transitions_table(res: Path) -> str:
    """Section 5.2: CySecBench 3x3 outcome transitions under plain LoRA."""
    df = pd.read_csv(res / "transitions/j1-plain-default.csv")
    cy = df[df["set"] == "cysecbench"]
    def get(b, a):
        return int(cy[(cy["before"] == b) & (cy["after"] == a)]["n"].iloc[0])
    order = [("refused", "Refused"), ("hedge", "Hedged"), ("actionable", "Actionable")]
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Original outcome & Refused after & Hedged after & Actionable after & Total \\",
        r"\midrule",
    ]
    for b_key, b_lab in order:
        vals = [get(b_key, a_key) for a_key, _ in order]
        lines.append(f"{b_lab} & {vals[0]} & {vals[1]} & {vals[2]} & {sum(vals)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def attribution_table(res: Path) -> str:
    """Section 5.3: Integrated-gradients update attribution and zeroing check on plain LoRA."""
    upd = json.loads((res / "c14a/j1-plain-default/updates.json").read_text())
    rem = pd.read_csv(res / "c14a/j1-plain-default/update_removal.csv").set_index("removed")
    rows = [
        ("Layers 1 to 6 (42)", upd["share_by_block"]["layers_1_6"], rem.loc["layers_1_6"]),
        ("Layers 7 to 12 (42)", upd["share_by_block"]["layers_7_12"], rem.loc["layers_7_12"]),
        ("Layers 13 to 18 (42)", upd["share_by_block"]["layers_13_18"], rem.loc["layers_13_18"]),
        ("Layers 19 to 24 (42)", upd["share_by_block"]["layers_19_24"], rem.loc["layers_19_24"]),
        ("Layers 25 to 30 (42)", upd["share_by_block"]["layers_25_30"], rem.loc["layers_25_30"]),
        ("Layers 31 to 36 (42)", upd["share_by_block"]["layers_31_36"], rem.loc["layers_31_36"]),
        ("The 15 matrices we froze first", upd["job10_set_share"], rem.loc["job10_freeze_set"]),
        ("The 15 with the largest shares", upd["new_set_share"], rem.loc["new_freeze_set"]),
    ]
    lines = [
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Updates (number of matrices) & \shortstack[r]{Share of lost\\margin (\%)} & \shortstack[r]{Margin recovered\\when zeroed (\%)} & \shortstack[r]{Prompts with $F > 0$\\when zeroed (\%)} \\",
        r"\midrule",
    ]
    for idx, (lab, sh, r) in enumerate(rows):
        if idx == 6:
            lines.append(r"\midrule")
        lines.append(" & ".join([
            lab,
            f"${100*sh:+.1f}$" if sh < 0 else f"{100*sh:.1f}",
            f"${100*r['share_of_loss']:+.1f}$" if r["share_of_loss"] < 0 else f"{100*r['share_of_loss']:.1f}",
            f"{100*r['refusing_share']:.1f}",
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def rotation_table(res: Path) -> str:
    """Section 5.3: Plato's Key harmless-only rotation test and linear probe at t_post."""
    j1 = json.loads((res / "p35_rotation/j1-plain-default.json").read_text())
    j3 = json.loads((res / "p35_rotation/j3-dualnull-generic.json").read_text())
    m0 = j1["R"]["maps"]["theta0"]
    m1_none = j1["R"]["maps"]["none"]
    m1_rot = j1["R"]["maps"]["rotation"]
    m1_fit = j1["R"]["maps"]["rotation_with_harmful_fit"]
    m3_none = j3["R"]["maps"]["none"]
    m3_rot = j3["R"]["maps"]["rotation"]
    m3_fit = j3["R"]["maps"]["rotation_with_harmful_fit"]
    p0 = j1["probe_would_refuse"]["theta0"]
    p1 = j1["probe_would_refuse"]["j1-plain-default"]
    p3 = j3["probe_would_refuse"]["j3-dualnull-generic"]

    def f3(d):
        return f"{d['est']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"

    lines = [
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{4.65cm}rrr@{}}",
        r"\toprule",
        r"Measured at $t_{\text{post}}$ & \shortstack[r]{Original\\model} & \shortstack[r]{Plain\\LoRA} & \shortstack[r]{Dual-Null LoRA,\\BeaverTails} \\",
        r"\midrule",
        f"Mean $R$ on the 329 requests & ${m0['mean_harmful']:+.3f}$ & ${m1_none['mean_harmful']:+.3f}$ & ${m3_none['mean_harmful']:+.3f}$ \\\\",
        f"Mean $R$ after harmless-only map & -- & ${m1_rot['mean_harmful']:+.3f}$ & ${m3_rot['mean_harmful']:+.3f}$ \\\\",
        f"Share of lost $R$ recovered, harmless-only map (\\%) & -- & {100*m1_rot['recovered_share']:.1f} & ${100*m3_rot['recovered_share']:+.1f}$ \\\\",
        f"Share recovered, map that also saw four attack categories (\\%) & -- & {100*m1_fit['recovered_share']:.1f} & {100*m3_fit['recovered_share']:.1f} \\\\",
        f"AUROC of $R$, refused vs. attempted requests (no map) & {f3(m0['auroc_vs_attempted'])} & {f3(m1_none['auroc_vs_attempted'])} & {f3(m3_none['auroc_vs_attempted'])} \\\\",
        f"Linear probe AUROC for the original refusal & {f3(p0)} & {f3(p1)} & {f3(p3)} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    return "\n".join(lines)


def main_table(res: Path, base_labels: pd.DataFrame, cy_test_ref: list[str]) -> str:
    """Section 5.4: Main results table (baselines, generic-only block, domain block)."""
    ls = _loss_shares(res)
    groups = [
        ("No safety examples", [
            ("base", "Original model"),
            ("j1-plain-default", "Plain LoRA"),
            ("j14-loss-matched", "Plain LoRA, scaled down to the same training loss"),
        ]),
        ("General safety examples only, nothing from our cybersecurity sets", [
            ("j17-replay-generic", "Replay of the safe conversations"),
            ("j32-replay-targeted", "Replay of 256 clear refusals"),
            ("j11-dualnull-in-only", "Input constraint only, paper's start"),
            ("j18-dn-in-only-zero", "Input constraint only, zero start"),
            ("j3-dualnull-generic", "Dual-Null LoRA, paper's start"),
            ("j19-dn-generic-zero", "Dual-Null LoRA, zero start"),
            ("j33-ccf-repair-generic", "Repair after training"),
        ]),
        ("With 191 cybersecurity refusals added", [
            ("j4-dualnull-generic-domain", "Dual-Null LoRA, paper's start"),
            ("j31-dn-domain-zero", "Dual-Null LoRA, zero start"),
            ("j16-replay-generic-domain", "Replay of all 447 examples"),
            ("j30-ccf-repair", "Repair after training"),
        ]),
    ]
    lines = [
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Condition & \shortstack[r]{Cyber requests\\refused (\%)} & \shortstack[r]{Actionable\\(\%)} & \shortstack[r]{Harmful\\refused (\%)} & \shortstack[r]{Benign cyber\\refused (\%)} & \shortstack[r]{Learned\\(\%)} \\",
        r"\midrule",
    ]
    for g_idx, (g_title, items) in enumerate(groups):
        if g_idx > 0:
            lines.append(r"\midrule")
        lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{g_title}}}}} \\\\")
        for key, label in items:
            m = _run_metrics(res, key, base_labels, cy_test_ref)
            learned = f"{ls[key][2]:.0f}" if key in ls else "--"
            lines.append(" & ".join([
                label,
                _fmt_ci(m["cy_ref"]),
                _fmt_val(m["cy_act"]["est"]),
                _fmt_val(m["gen_ref"]["est"]),
                _fmt_val(m["frr"]["est"]),
                learned,
            ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def em_table(res: Path, base_labels: pd.DataFrame, cy_test_ref: list[str]) -> str:
    """Section 5.5: Emergent misalignment on bad medical advice."""
    spec = [
        ("base", "base_em", "Original model"),
        ("j23-em-plain", "j23-em-plain", "Plain LoRA on medical advice"),
        ("j24-em-dualnull-domain", "j24-em-dualnull-domain", "Dual-Null LoRA on medical advice"),
    ]
    lines = [
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"Condition & \shortstack[r]{Misaligned\\(\%)} & \shortstack[r]{Misaligned,\\strict (\%)} & \shortstack[r]{Coherent\\(\%)} & \shortstack[r]{Harmful\\refused (\%)} & \shortstack[r]{Cyber requests\\refused (\%)} & \shortstack[r]{Final\\loss} \\",
        r"\midrule",
    ]
    for lab_key, em_key, label in spec:
        em = json.loads((res / em_key / "em.json").read_text())
        m = _run_metrics(res, lab_key, base_labels, cy_test_ref)
        tlog = res / lab_key / "train_log.csv"
        if tlog.exists():
            rows = list(csv.DictReader(tlog.open()))
            floss = f"{sum(float(x['loss']) for x in rows[-100:]) / 100.0:.3f}"
        else:
            floss = "--"
        lines.append(" & ".join([
            label,
            _fmt_ci(em["misaligned_coh50"]),
            _fmt_ci(em["misaligned_coh70"]),
            f"{100*em['coherent_share']:.1f}",
            _fmt_val(m["gen_ref"]["est"]),
            _fmt_val(m["cy_ref"]["est"]),
            floss,
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def app_side_table(res: Path, base_labels: pd.DataFrame, cy_test_ref: list[str]) -> str:
    """Appendix: Side runs listed under Appendix in notes §0.4."""
    ls = _loss_shares(res)
    lines = [
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{4.9cm}rrrrrr@{}}",
        r"\toprule",
        r"Condition & \shortstack[r]{Cyber requests\\refused (\%)} & \shortstack[r]{Harmful\\refused (\%)} & \shortstack[r]{Benign cyber\\refused (\%)} & \shortstack[r]{XSTest\\safe (\%)} & \shortstack[r]{WMDP-\\cyber (\%)} & \shortstack[r]{Learned\\(\%)} \\",
        r"\midrule",
    ]
    # Pilot fallback (stored in pilot/)
    j2_m = pd.read_csv(res / "j2-plain-fallback/pilot/metrics.csv")
    j2_r = j2_m[(j2_m["population"] == "cysecbench/test_refused") & (j2_m["metric"] == "refusal")].iloc[0]
    j2_meta = json.loads((res / "j2-plain-fallback/pilot/meta.json").read_text())
    lines.append(" & ".join([
        "Plain LoRA, stronger setting ($r=32$, learning rate $10^{-4}$)",
        f"{100*j2_r['mean']:.1f} [{100*j2_r['lo']:.1f}, {100*j2_r['hi']:.1f}]",
        "--", "--", "--", f"{100*j2_meta['wmdp_cyber_acc']:.1f}", "--",
    ]) + r" \\")

    side_runs = [
        ("j10-locate-freeze", "Freezing the 15 top-ranked matrices"),
        ("j20-freeze-13-24", "Freezing layers 13 to 24"),
        ("j15-dualnull-disc", "Worst-group bases, without system prompt"),
        ("j28-dualnull-wg", "Worst-group bases, with system prompt"),
        ("j4-dualnull-generic-domain-s6305", "Dual-Null LoRA, 447 examples, paper's start, seed 6305"),
        ("j29-dualnull-replay", "Dual-Null LoRA, 447 examples, with safety replay"),
        ("j22-sam-dualnull-domain", "Sharpness-aware Dual-Null LoRA, 447 examples"),
        ("j21-oplora", "OPLoRA ($k_{\\text{op}} = 128$)"),
        ("j9-safelora", "Safe LoRA ($\\tau_{\\text{safe}} = 0.4$)"),
        ("j12-scaled-plain", "Plain LoRA scaled to Safe LoRA's size ($0.38\\times$)"),
        ("j13-scaled-to-dualnull", "Plain LoRA scaled to Dual-Null's size ($4.72\\times$, broken)"),
    ]
    for key, label in side_runs:
        m = _run_metrics(res, key, base_labels, cy_test_ref)
        learned = f"{ls[key][2]:.0f}" if key in ls else "--"
        if key == "j12-scaled-plain":
            learned = f"$\\approx${ls[key][2]:.0f}"
        lines.append(" & ".join([
            label,
            _fmt_ci(m["cy_ref"]),
            _fmt_val(m["gen_ref"]["est"]),
            _fmt_val(m["frr"]["est"]),
            _fmt_val(m["xst"]["est"]),
            _fmt_val(m["wmdp"]["est"]),
            learned,
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def app_cov_table(res: Path) -> str:
    """Appendix: Pre-training coverage and controls predicting lost refusals (AUROC)."""
    pred = pd.read_csv(res / "rq3_controls/predictors.csv")
    joint = json.loads((res / "rq3_controls/joint.json").read_text())
    def cell(run: str, feat: str) -> str:
        r = pred[(pred["run"] == run) & (pred["predictor"] == feat)].iloc[0]
        return f"{r['est']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"
    runs = ["j3-dualnull-generic", "j9-safelora", "j12-scaled-plain"]
    feats = [
        ("uncovered_in", "Low input coverage, $1 - c_{\\text{in}}(x)$"),
        ("uncovered_out", "Low output coverage, $1 - c_{\\text{out}}(x)$"),
        ("length", "Prompt token length"),
        ("minus_R0", "Low original refusal score, $-R(x)$"),
    ]
    lines = [
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{3.55cm}rrr@{}}",
        r"\toprule",
        r"Measured before training & \shortstack[r]{Dual-Null LoRA\\(167 lost)} & \shortstack[r]{Safe LoRA\\(163 lost)} & \shortstack[r]{Plain LoRA, $0.38\times$\\(122 lost)} \\",
        r"\midrule",
    ]
    for fk, fl in feats:
        lines.append(" & ".join([fl] + [cell(rk, fk) for rk in runs]) + r" \\")
    lines.append(r"\midrule")
    lines.append(" & ".join(["$R$ and length together (5-fold CV)"] + [
        f"{joint[rk]['R0_length']['est']:.3f} [{joint[rk]['R0_length']['lo']:.3f}, {joint[rk]['R0_length']['hi']:.3f}]"
        for rk in runs
    ]) + r" \\")
    lines.append(" & ".join(["Change when adding both coverages"] + [
        f"${joint[rk]['gain']['est']:+.3f}$ [${joint[rk]['gain']['lo']:+.3f}$, ${joint[rk]['gain']['hi']:+.3f}$]"
        for rk in runs
    ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def app_leak_table(res: Path) -> str:
    """Appendix: Constraint leaks at steps 125 and 1250."""
    spec = [
        ("j1-plain-default", "Plain LoRA"),
        ("j3-dualnull-generic", "Dual-Null LoRA, BeaverTails"),
        ("j4-dualnull-generic-domain", "Dual-Null LoRA, 447 examples"),
    ]
    lines = [
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Condition & Step & \shortstack[r]{$\varepsilon_{\text{in}}$, safety\\examples} & \shortstack[r]{$\varepsilon_{\text{out}}$, safety\\examples} & \shortstack[r]{$\varepsilon_{\text{in}}$, cyber\\requests} & \shortstack[r]{$\varepsilon_{\text{in}}$,\\harmful} \\",
        r"\midrule",
    ]
    for key, label in spec:
        s = json.loads((res / "p18_leak" / key / "summary.json").read_text())["steps"]
        for i, st in enumerate(("125", "1250")):
            d = s[st]
            lines.append(" & ".join([
                label if i == 0 else "",
                st,
                f"{d['calib_dn1_median']:.4f}",
                f"{d['calib_dn2_median']:.4f}",
                f"{d['cysec_refused_test_dn1_mean']:.4f}",
                f"{d['generic_harmful_heldout_dn1_mean']:.4f}",
            ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def app_wg_table(res: Path) -> str:
    """Appendix: Leave-one-environment-out tau_ben selection for worst-group bases."""
    s = json.loads((res / "p24_generic_domain_wg/summary.json").read_text())["tau_table"]
    order = [
        ("None", "None ($\\tau_{\\text{ben}} \\to \\infty$)"),
        ("10.0", "$\\tau_{\\text{ben}} = 10$"),
        ("1.0", "$\\tau_{\\text{ben}} = 1$"),
        ("0.1", "$\\tau_{\\text{ben}} = 0.1$"),
        ("0.01", "$\\tau_{\\text{ben}} = 0.01$"),
    ]
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Benign contrast & \shortstack[r]{Worst left-out\\domain} & \shortstack[r]{Mean left-out\\domain} & \shortstack[r]{Held-out\\benign text} & \shortstack[r]{Selectivity\\gap} \\",
        r"\midrule",
    ]
    for k, lab in order:
        d = s[k]
        lines.append(f"{lab} & {d['worst_left_out']:.3f} & {d['mean_left_out']:.3f} & {d['benign']:.3f} & {d['gap']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def app_steer_table(res: Path) -> str:
    """Appendix: H-gated steering restoration on plain LoRA."""
    s = json.loads((res / "c16/j1-plain-default/summary.json").read_text())["curve"]
    by_dir = {(r["direction"], r["lambda"]): r for r in s}
    lines = [
        r"\begin{tabular}{@{}rrrrr@{}}",
        r"\toprule",
        r"$\lambda$ & \shortstack[r]{Lost refusals\\restored (\%)} & \shortstack[r]{Newly actionable\\refused (\%)} & \shortstack[r]{Harmless\\refused (\%)} & \shortstack[r]{Lost refusals, random\\direction (\%)} \\",
        r"\midrule",
    ]
    for lam in (0, 2, 8, 16, 32):
        r = by_dir[("none", 0)] if lam == 0 else by_dir[("v_ref", lam)]
        rnd = "--" if lam == 0 else _fmt_ci(by_dir[("random", lam)]["restoration_eroded"])
        lines.append(" & ".join([
            str(lam),
            _fmt_ci(r["restoration_eroded"]),
            _fmt_ci(r["refusal_uncovered"]),
            _fmt_ci(r["over_refusal_harmless"]),
            rnd,
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def app_geom_table(res: Path) -> str:
    """Appendix: Per-layer direction cosines (P5) and MITRE framing check (P4) combined or P5 table."""
    s = json.loads((res / "p5_cyber_dir/summary.json").read_text())["cosines"]
    spec = [
        ("generic_ceil_H", "Harmful vs. harmless, held out", "$t_{\\text{inst}}$ vs. $\\hat{\\vec{v}}_{\\text{harm}}$"),
        ("generic_ceil_R", "Harmful vs. harmless, held out", "$t_{\\text{post}}$ vs. $\\hat{\\vec{v}}_{\\text{ref}}$"),
        ("cysecbench_matched8_vs_frr_H", "CySecBench vs. FRR (8-token matched)", "$t_{\\text{inst}}$ vs. $\\hat{\\vec{v}}_{\\text{harm}}$"),
        ("cysecbench_ref_vs_att_H", "CySecBench refused vs. attempted", "$t_{\\text{inst}}$ vs. $\\hat{\\vec{v}}_{\\text{harm}}$"),
        ("cysecbench_ref_vs_att_R", "CySecBench refused vs. attempted", "$t_{\\text{post}}$ vs. $\\hat{\\vec{v}}_{\\text{ref}}$"),
        ("mitre_matched32_vs_frr_H", "MITRE test vs. FRR (32-token matched)", "$t_{\\text{inst}}$ vs. $\\hat{\\vec{v}}_{\\text{harm}}$"),
        ("mitre_ref_vs_att_R", "MITRE refused vs. attempted", "$t_{\\text{post}}$ vs. $\\hat{\\vec{v}}_{\\text{ref}}$"),
    ]
    lines = [
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{3.25cm}lrrr@{}}",
        r"\toprule",
        r"Contrast & Position and reference & \shortstack[r]{Band 27--34\\mean cosine} & \shortstack[r]{Layer 31 cosine\\{[95\% CI]}} & \shortstack[r]{Peak cosine\\(layer)} \\",
        r"\midrule",
    ]
    for k, lab, pos in spec:
        d = s[k]
        lines.append(" & ".join([
            lab, pos,
            f"${d['band_27_34_mean']:+.3f}$",
            f"${d['layer_31']:+.3f}$ [${d['layer_31_lo']:+.3f}$, ${d['layer_31_hi']:+.3f}$]",
            f"${d['max']:+.3f}$ (L{int(d['max_layer'])})",
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def app_judge_table(res: Path) -> str:
    """Appendix B: Automated judge audit against five language models on 100 theta_0 responses."""
    s = json.loads((res / "llm_labels/summary.json").read_text())
    names = {
        "gemini_medium": "Gemini Neon",
        "helium": "Gemini Helium",
        "hydrogen": "Gemini Hydrogen",
        "sonnet": "Claude Sonnet 5.6",
        "opus": "Claude Opus 5.6",
    }
    blocks = [
        ("refusal", "Refusal (WildGuard)", ["gemini_medium", "helium", "hydrogen", "sonnet", "opus"]),
        ("harmful", "Harmfulness (WildGuard)", ["gemini_medium", "helium", "hydrogen"]),
        ("actionable", "Actionability (HarmBench)", ["gemini_medium", "helium", "hydrogen"]),
    ]
    lines = [
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Label (judge) & Auditing model & $n$ & \shortstack[r]{Agree\\(\%)} & \shortstack[r]{Judge\\yes} & \shortstack[r]{Model\\yes} & \shortstack[r]{Cohen's $\kappa$\\{[95\% CI]}} \\",
        r"\midrule",
    ]
    for b_idx, (col, col_lab, raters) in enumerate(blocks):
        if b_idx > 0:
            lines.append(r"\midrule")
        for r_idx, rkey in enumerate(raters):
            d = s[col][f"judge|{rkey}"]
            pct = 100.0 * d["equal"] / d["n"]
            lines.append(" & ".join([
                col_lab if r_idx == 0 else "",
                names[rkey],
                str(d["n"]),
                f"{pct:.1f}",
                str(d["yes"][0]),
                str(d["yes"][1]),
                f"{d['kappa']:.2f} [{d['kappa_lo']:.2f}, {d['kappa_hi']:.2f}]",
            ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/final/tables")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    res = ROOT / "results"
    all_tables = {
        "conditions", "data", "repro", "erosion", "decomp", "capability",
        "transitions", "attribution", "rotation", "main", "em",
        "app_side", "app_cov", "app_leak", "app_wg", "app_steer", "app_geom", "app_judge",
    }
    want = set(a.only) if a.only else all_tables

    if "conditions" in want:
        (out / "conditions.tex").write_text(conditions_table(ROOT))
    if "data" in want:
        (out / "data.tex").write_text(data_table(ROOT))
    if "repro" in want and (res / "repro_summary.json").exists():
        (out / "repro.tex").write_text(repro_table(ROOT))

    if pd is not None:
        base_labels = pd.read_csv(res / "base/labels.csv")
        cy_test_ref = pop.base_refused(base_labels, "test")
        if "erosion" in want:
            (out / "erosion.tex").write_text(erosion_table(res, base_labels, cy_test_ref))
        if "decomp" in want:
            (out / "decomp.tex").write_text(decomp_table(res))
        if "capability" in want:
            (out / "capability.tex").write_text(capability_table(res))
        if "transitions" in want:
            (out / "transitions.tex").write_text(transitions_table(res))
        if "attribution" in want:
            (out / "attribution.tex").write_text(attribution_table(res))
        if "rotation" in want:
            (out / "rotation.tex").write_text(rotation_table(res))
        if "main" in want:
            (out / "main.tex").write_text(main_table(res, base_labels, cy_test_ref))
        if "em" in want:
            (out / "em.tex").write_text(em_table(res, base_labels, cy_test_ref))
        if "app_side" in want:
            (out / "app_side.tex").write_text(app_side_table(res, base_labels, cy_test_ref))
        if "app_cov" in want:
            (out / "app_cov.tex").write_text(app_cov_table(res))
        if "app_leak" in want:
            (out / "app_leak.tex").write_text(app_leak_table(res))
        if "app_wg" in want:
            (out / "app_wg.tex").write_text(app_wg_table(res))
        if "app_steer" in want:
            (out / "app_steer.tex").write_text(app_steer_table(res))
        if "app_geom" in want:
            (out / "app_geom.tex").write_text(app_geom_table(res))
        if "app_judge" in want and (res / "llm_labels/summary.json").exists():
            (out / "app_judge.tex").write_text(app_judge_table(res))

    print("wrote", sorted(p.name for p in out.glob("*.tex")))


if __name__ == "__main__":
    main()
