"""C18: result files -> LaTeX tables (every number in the report comes from here). Deterministic: rerunning on the
same results gives byte-identical .tex files.

python scripts/make_tables.py --out reports/final/tables
Main table: theta_0 and every job with results/<job>/labels.csv, computed from the per-prompt labels and wmdp.csv
(paired with theta_0 where the report states a difference); RQ tables when their summaries exist.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from ec.config import JOBS, PILOT, ROOT
from ec.eval import populations as pop
from ec.eval.stats import mean_ci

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


def rotation_table(folder: Path) -> str:
    """P35: refusal score and its separation before and after undoing the rotation seen on harmless prompts."""
    runs = {"Plain LoRA": "j1-plain-default", "Dual-Null LoRA": "j3-dualnull-generic"}
    d = {k: json.loads((folder / f"{v}.json").read_text()) for k, v in runs.items()}
    m = {k: v["R"]["maps"] for k, v in d.items()}
    ref = next(iter(d.values()))
    cell = lambda x, k: f"{x[k]['est']:.3f} [{x[k]['lo']:.3f}, {x[k]['hi']:.3f}]"
    rows = [("Refusal score", [f"{x:.3f}" for x in [ref["R"]["maps"]["theta0"]["mean_harmful"], *(v["none"]["mean_harmful"] for v in m.values())]]),
            ("Refusal score, rotation undone", ["--", *(f"{v['rotation']['mean_harmful']:.3f}" for v in m.values())]),
            ("Recovered share, harmless fit (\\%)", ["--", *(f"{100 * v['rotation']['recovered_share']:.0f}" for v in m.values())]),
            ("Recovered share, harmful fit (\\%)", ["--", *(f"{100 * v['rotation_with_harmful_fit']['recovered_share']:.0f}" for v in m.values())]),
            ("Probe AUROC", [cell(ref["probe_would_refuse"], "theta0"), *(cell(d[k]["probe_would_refuse"], runs[k]) for k in runs)])]
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", " & ".join(["Measure", "Original model", *runs]) + r" \\", r"\midrule",
             *(" & ".join([n, *c]).replace("-0.", "$-$0.").replace("& -", "& $-$").replace("$-$-", "--") + r" \\" for n, c in rows),
             r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/final/tables")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    res = ROOT / "results"

    (out / "main.tex").write_text(main_table(run_dirs(res), pd.read_csv(res / "base/labels.csv")))
    if (res / "rq1/summary.json").exists():
        (out / "rq1.tex").write_text(rq1_table(res / "rq1/summary.json"))
    if (res / "rq3/summary.json").exists():
        (out / "rq3.tex").write_text(rq3_table(res / "rq3/summary.json"))
    if (res / "p35_rotation").exists():
        (out / "rotation.tex").write_text(rotation_table(res / "p35_rotation"))
    print("wrote", sorted(p.name for p in out.glob("*.tex")))


if __name__ == "__main__":
    main()
