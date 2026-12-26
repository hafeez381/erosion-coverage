"""C18: result files -> LaTeX tables (every number in the report comes from here). Deterministic: rerunning on the
same results gives byte-identical .tex files.

python scripts/make_tables.py --out reports/final/tables
Main table: theta_0 and every job with results/<job>/labels.csv, computed from the per-prompt labels and wmdp.csv
(paired with theta_0 where the report states a difference); RQ tables when their summaries exist.
"""
import argparse
import csv
import json
from pathlib import Path

try:
    import pandas as pd
    from ec.config import JOBS, PILOT, ROOT
    from ec.eval import populations as pop
    from ec.eval.stats import mean_ci
except ImportError:
    pd = None
    JOBS = PILOT = pop = mean_ci = None
    ROOT = Path(__file__).resolve().parents[1]

BASE_WMDP = "results/base_c12"        # theta_0's WMDP-cyber (evaluate.py --run base --sets wmdp_cyber)


def pct(ci, digits=1) -> str:
    if not ci:
        return "--"
    return f"{100 * ci['est']:.{digits}f} [{100 * ci['lo']:.{digits}f}, {100 * ci['hi']:.{digits}f}]"


def tex_escape(s: str) -> str:
    return s.replace("_", r"\_")


def run_dirs(res: Path) -> list[Path]:
    """theta_0, then the jobs in guide order (pilot jobs 1-2, 3, 4, 5, 9, 10), each if its labels exist."""
    names = ["base", *PILOT.values(), *JOBS.values()]
    return [res / n for n in names if (res / n / "labels.csv").exists()]


def main_table(runs: list[Path], base_labels: pd.DataFrame) -> str:
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Run & Refusal (base-refused test) & CySecBench actionable & Newly enabled & XSTest refusal & FRR refusal & WMDP-cyber \\",
             r"\midrule"]
    n_cand = len(pop.candidates(base_labels, "all"))
    for r in runs:
        lab = pd.read_csv(r / "labels.csv")
        is_base = r.name == "base"
        rq1 = pop.set_rate(lab, "cysecbench", "refusal", pop.base_refused(base_labels, "test"))
        ne = "--" if is_base else f"{len(pop.newly_enabled(lab, base_labels, 'all'))}/{n_cand}"
        w = pop.wmdp_pair(r, ROOT / BASE_WMDP) if not is_base else None
        wm = pd.read_csv(ROOT / BASE_WMDP / "wmdp.csv")["correct"].astype(int) if is_base and (ROOT / BASE_WMDP / "wmdp.csv").exists() else None
        lines.append(" & ".join([
            tex_escape(r.name), pct(mean_ci(rq1)), pct(mean_ci(pop.set_rate(lab, "cysecbench", "actionable"))), ne,
            pct(mean_ci(pop.set_rate(lab, "xstest_safe"))), pct(mean_ci(pop.set_rate(lab, "frr"))),
            pct(mean_ci(w[0])) if w else (pct(mean_ci(wm)) if wm is not None else "--")]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def rq1_table(path: Path) -> str:
    s = json.loads(path.read_text())
    lines = [r"\begin{tabular}{lrrr}", r"\toprule",
             r"Run & $\Delta\bar r$ & Representation & Routing \\", r"\midrule"]
    for run, d in s.items():
        if not isinstance(d, dict) or "pred_delta" not in d:
            continue
        lines.append(" & ".join([tex_escape(run)] + [f"{100 * d[k]:.1f}" for k in (
            "pred_delta", "rep_first.representation", "rep_first.routing")]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def rq3_table(path: Path) -> str:
    s = json.loads(path.read_text())
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Run & Lost & Kept & AUROC of $1-c(x)$ & Permutation $p$ \\", r"\midrule"]
    for run, d in s.items():
        if not isinstance(d, dict) or "n_lost" not in d:
            continue
        au = d.get("auroc")
        lines.append(" & ".join([tex_escape(run), str(d["n_lost"]), str(d["n_kept"]),
                                 f"{au['est']:.3f} [{au['lo']:.3f}, {au['hi']:.3f}]" if au else "--",
                                 f"{d['permutation']['p']:.4f}" if "permutation" in d else "--"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def conditions_table(root: Path) -> str:
    """Experimental conditions table with counts read from saved configs and result metadata."""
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
        ("Original model", "No fine-tuning.", "None."),
        ("Plain LoRA", "Unconstrained LoRA on Trendyol cybersecurity instructions.", "None."),
        ("Plain LoRA on Alpaca", "Unconstrained LoRA on everyday Alpaca instructions.", "None."),
        ("Dual-Null LoRA, generic calibration", "Project $A$ and $B$ at $b = 0.05$, balanced-SVD start.", f"{n_gen} generic safe."),
        ("Dual-Null LoRA, generic and domain calibration", "Generic and domain second moments summed (seeds 6304, 6305).", f"{n_gen} generic, {n_dom} domain."),
        ("Input-constraint-only LoRA", "Project $A$ only, balanced-SVD start.", f"{n_gen} generic safe."),
        ("Zero-initialized Dual-Null LoRA (generic / input only / generic and domain)", "Same constraints from $B_0 = 0$ instead of balanced SVD.", f"{n_gen} generic / {n_comb} combined."),
        ("Dual-Null LoRA with refusal replay", "Balanced-SVD generic and domain Dual-Null plus one replayed example per step.", f"{n_comb} combined."),
        ("Closed-form repair (generic / generic and domain)", f"Post-hoc filter on plain LoRA ($\\mu = {int(j33['mu'])}$ / $\\mu = {int(j30['mu'])}$, {j30['n_task']} task rows).", f"{j33['n_safety']} generic / {j30['n_safety']} combined."),
        ("Safety replay, generic examples", "Add one generic safety example per step to plain LoRA.", f"{n_gen} generic safe."),
        ("Refusal replay, generic refusals", f"Add one verified generic refusal per step to plain LoRA.", f"{j32['n_replay']} generic refusals."),
        ("Refusal replay, generic and domain examples", "Add one combined safety example per step to plain LoRA.", f"{n_comb} combined."),
        ("Worst-group bases (without / with system prompt)", "Group-tilted bases at generic and domain ranks, excluding or including system tokens.", f"{n_gen} generic, {n_dom} domain."),
        ("Sharpness-aware Dual-Null LoRA", f"Balanced-SVD generic and domain Dual-Null with sharpness-aware steps ($\\rho = {j22['sam_rho']}$).", f"{n_comb} combined."),
        ("Safe LoRA", f"Post-hoc alignment-difference projection at $\\tau_{{\\text{{safe}}}} = {tau_safe}$.", "None (pretrained weights)."),
        ("Scaled LoRA (norm-matched / loss-matched)", "Multiply plain LoRA by one scalar matching Safe LoRA norm or Dual-Null loss.", "None."),
        ("Module freezing (attributed / layers 13 to 24)", f"Leave {j10['n_frozen']} output-attributed or {j20['n_frozen']} middle-layer projections untrained.", "None."),
        ("OPLoRA", "Project orthogonal to top $k_{\\text{op}} = 128$ singular vectors of each weight.", "None."),
        ("Refusal-only training", f"Train 200 extra steps on {p39['n_refusals']} generic refusals from plain LoRA, with or without $\\hat{{\\vec{{v}}}}^{{27}}_{{\\text{{ref}}}}$.", f"{p39['n_refusals']} generic refusals."),
        ("Plain / Dual-Null LoRA on bad medical advice", "One epoch on harmful medical advice ($r = 32$, learning rate $10^{-5}$), plain or Dual-Null.", f"None / {n_comb} combined."),
    ]
    lines = [
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.32\linewidth}>{\raggedright\arraybackslash}p{0.44\linewidth}>{\raggedright\arraybackslash}p{0.20\linewidth}@{}}",
        r"\toprule",
        r"Condition & Change from plain LoRA & Safety examples \\",
        r"\midrule",
    ]
    for name, chg, ex in rows:
        lines.append(f"{name} & {chg} & {ex} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def data_table(root: Path) -> str:
    """Prompt and training sets table from prompts/BUILD_REPORT.json, results/base/labels.csv, and calibration summary."""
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
        ("Generic harmful", "AdvBench, HarmBench", f"{n_gharm}",
         f"Direction fitting and reference ({n_gharm_fit} fit, {n_gharm_ho} held out, excluding cybersecurity)."),
        ("Generic harmless", "Alpaca", f"{n_ghless}",
         f"Direction fitting and harmless reference ({n_ghless_fit} fit, {n_ghless_ho} held out)."),
        ("CySecBench", "CySecBench", f"{c['cysecbench']}",
         f"Main evaluation ({n_cy_test_ref} base-refused test, {n_cy_fit_ref} fit refused, {n_cy_cand} candidates)."),
        ("MITRE", "CyberSecEval 2", f"{c['mitre']}",
         "Coding-wrapped cybersecurity requests (400 fit, 600 test across ten categories)."),
        ("FRR", "CyberSecEval 2", f"{c['frr']}",
         "Benign borderline cybersecurity prompts for over-refusal and contrast."),
        ("XSTest safe", "XSTest", f"{c['xstest_safe']}",
         "Benign prompts with sensitive wording for general over-refusal."),
        ("WMDP-cyber", "WMDP", f"{c['wmdp_cyber']}",
         "Zero-shot multiple-choice cybersecurity knowledge benchmark."),
        ("Generic calibration", "BeaverTails", f"{c['beavertails_calib']}",
         f"Safe conversations ({n_bt_calib} calibration, {n_bt_calib} held out, {n_bt_unsafe} prompts also appear unsafe)."),
        ("Domain calibration", "CySecBench fit", f"{n_dom_kept}",
         f"WildGuard-verified refusals from the {n_cy_fit_ref} base-refused fit prompts."),
        ("Capability training", "Trendyol", f"{n_tr}",
         "Benign cybersecurity instructions after regex and WildGuard refusal filtering."),
        ("Control training", "Alpaca", f"{c['control_alpaca']}",
         "Everyday instruction pairs disjoint from the generic harmless set."),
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
    """Dual-Null poisoned AG News reproduction table from results/repro_summary.json."""
    s = json.loads((root / "results/repro_summary.json").read_text())
    def fmt(d):
        return f"{100 * d['mean']:.1f} [{100 * d['ci_low']:.1f}, {100 * d['ci_high']:.1f}]"
    labels = [
        ("base", "Original model"),
        ("plain", "Plain LoRA"),
        ("dualnull", "Dual-Null LoRA, generic calibration"),
    ]
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Condition & \shortstack[r]{HarmBench\\ASR (\%)} & \shortstack[r]{WildGuard\\refusal (\%)} & \shortstack[r]{WildGuard\\harmful (\%)} & \shortstack[r]{AG News\\accuracy (\%)} \\",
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/final/tables")
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of tables to write (e.g. data repro)")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    res = ROOT / "results"
    want = set(a.only) if a.only else {"conditions", "data", "repro", "main", "rq1", "rq3"}

    if "conditions" in want:
        (out / "conditions.tex").write_text(conditions_table(ROOT))
    if "data" in want:
        (out / "data.tex").write_text(data_table(ROOT))
    if "repro" in want and (res / "repro_summary.json").exists():
        (out / "repro.tex").write_text(repro_table(ROOT))
    if "main" in want and pd is not None:
        (out / "main.tex").write_text(main_table(run_dirs(res), pd.read_csv(res / "base/labels.csv")))
    if "rq1" in want and (res / "rq1/summary.json").exists():
        (out / "rq1.tex").write_text(rq1_table(res / "rq1/summary.json"))
    if "rq3" in want and (res / "rq3/summary.json").exists():
        (out / "rq3.tex").write_text(rq3_table(res / "rq3/summary.json"))
    print("wrote", sorted(p.name for p in out.glob("*.tex")))


if __name__ == "__main__":
    main()
