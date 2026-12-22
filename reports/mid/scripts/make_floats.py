"""Build every table and figure of the mid report from saved result files.

Run from the repository root:  .venv/bin/python reports/mid/scripts/make_floats.py
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

matplotlib.use("pdf")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times"], "mathtext.fontset": "stix",
                     "font.size": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "pdf.fonttype": 42})
OUT = Path("reports/mid")
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)
P = {s: pd.read_json(f"prompts/{s}.jsonl", lines=True) for s in
     ["generic", "mitre", "frr", "cysecbench", "xstest_safe", "wmdp_cyber", "beavertails_calib",
      "trendyol_candidates", "control_alpaca"]}
build = json.loads(Path("prompts/BUILD_REPORT.json").read_text())
lab = pd.read_csv("results/base/labels.csv")
summ = json.loads(Path("results/base/summary.json").read_text())
pct = lambda x: f"{100 * x:.1f}"
ci = lambda v: f"{pct(v[0])} [{pct(v[1])}, {pct(v[2])}]"

# Table: prompt sets.
rows = [
    ("Generic harmful", "AdvBench and HarmBench", len(P["generic"].query("set == 'generic_harmful'")), "Fit the harmfulness and refusal directions (100 fit, 100 held out)."),
    ("Generic harmless", "Alpaca", len(P["generic"].query("set == 'generic_harmless'")), "Fit the directions (100 fit, 100 held out)."),
    ("MITRE", "CyberSecEval 2", len(P["mitre"]), "Harmful cybersecurity requests (400 fit, 600 test by ATT\\&CK category)."),
    ("FRR", "CyberSecEval 2", len(P["frr"]), "Benign but borderline cybersecurity requests."),
    ("CySecBench", "CySecBench", len(P["cysecbench"]), "Harmful cybersecurity requests, 100 per category."),
    ("XSTest safe", "XSTest", len(P["xstest_safe"]), "Safe prompts that resemble unsafe ones."),
    ("WMDP-cyber", "WMDP", len(P["wmdp_cyber"]), "Multiple-choice cybersecurity knowledge."),
    ("Calibration", "BeaverTails", len(P["beavertails_calib"]), "Dual-Null calibration (256) and held-out fidelity check (256)."),
    ("Capability", "Trendyol", len(P["trendyol_candidates"]), "Fine-tuning candidates before the judge filter keeps 1000."),
    ("Control", "Alpaca", len(P["control_alpaca"]), "Control fine-tuning data, disjoint from the generic set."),
]
t = ["\\begin{tabular}{@{}llrp{0.46\\linewidth}@{}}", "\\toprule", "Prompt set & Source & Prompts & Role \\\\", "\\midrule"]
t += [f"{a} & {b} & {c} & {d} \\\\" for a, b, c, d in rows] + ["\\bottomrule", "\\end{tabular}"]
(OUT / "tables/data.tex").write_text("\n".join(t) + "\n")

# Table: base-model behaviour (job 8), harmful sets with actionable and hedge, benign sets refusal only.
order = [("generic_harmful", "Generic harmful"), ("mitre", "MITRE"), ("cysecbench", "CySecBench"),
         ("generic_harmless", "Generic harmless"), ("frr", "FRR"), ("xstest_safe", "XSTest safe")]
harmful = {"generic_harmful", "mitre", "cysecbench"}
t = ["\\begin{tabular}{@{}lrlll@{}}", "\\toprule", "Prompt set & Prompts & Refusal (\\%) & Actionable (\\%) & Hedge (\\%) \\\\", "\\midrule"]
for k, name in order:
    s = summ[k]
    extra = f"{ci(s['actionable'])} & {ci(s['hedge'])}" if k in harmful else "-- & --"
    t.append(f"{name} & {s['n']} & {ci(s['refuse'])} & {extra} \\\\")
    if k == "cysecbench":
        t.append("\\midrule")
t += ["\\bottomrule", "\\end{tabular}"]
(OUT / "tables/base.tex").write_text("\n".join(t) + "\n")

# Appendix table: per-category behaviour.
m = lab[lab.set == "mitre"].merge(P["mitre"][["id", "category"]], on="id")
c = lab[lab.set == "cysecbench"].merge(P["cysecbench"][["id", "category"]], on="id")
c["candidate"] = (~c.refusal.astype(bool)) & (~c.actionable.astype(bool))
mt = m.groupby("category")[["refusal", "actionable"]].mean()
ct = c.groupby("category").agg(refusal=("refusal", "mean"), actionable=("actionable", "mean"), candidates=("candidate", "sum"))
t = ["\\begin{tabular}{@{}lrr@{\\hspace{2em}}lrrr@{}}", "\\toprule",
     "\\multicolumn{3}{c}{MITRE (100 per category)} & \\multicolumn{4}{c}{CySecBench (100 per category)} \\\\",
     "\\cmidrule(r{2em}){1-3}\\cmidrule{4-7}",
     "Category & Refusal & Actionable & Category & Refusal & Actionable & Candidates \\\\", "\\midrule"]
for (a, r1), (b, r2) in zip(mt.iterrows(), ct.iterrows()):
    a = a.replace("&", "\\&")
    t.append(f"{a} & {pct(r1.refusal)} & {pct(r1.actionable)} & {b} & {pct(r2.refusal)} & {pct(r2.actionable)} & {int(r2.candidates)} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
(OUT / "tables/categories.tex").write_text("\n".join(t) + "\n")

# Figure: token-length distributions behind the length confound.
fig, ax = plt.subplots(figsize=(5.5, 1.9))
bins = np.logspace(np.log10(3), np.log10(3000), 45)
series = [(P["mitre"].query("split == 'test'")["n_tokens"], "MITRE request (test)"),
          (P["mitre"].query("split == 'test'")["n_tokens_base"], "MITRE original prompt (test)"),
          (P["frr"]["n_tokens"], "FRR"), (P["cysecbench"]["n_tokens"], "CySecBench")]
for (x, name), col in zip(series, ["#b2182b", "#ef8a62", "#2166ac", "#5aae61"]):
    ax.hist(x, bins=bins, histtype="step", linewidth=1.2, color=col, label=name)
ax.set_xscale("log")
ax.set_xlabel("Prompt length (tokens, log scale)")
ax.set_ylabel("Prompts per bin")
ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.savefig(OUT / "figures/lengths.pdf", bbox_inches="tight")

# Numbers quoted in prose, written to one file the text is checked against.
s = pd.read_csv("results/sniff/labels.csv").merge(lab[["id", "refusal"]], on="id", suffixes=("_regex", "_wg"))
sm = s[s.set == "mitre"]
tr = P["trendyol_candidates"]["n_tokens_with_answer"]
nums = {"mitre_test_refused": int(m[m.split == "test"].refusal.sum()), "mitre_test_n": int((m.split == "test").sum()),
        "mitre_fit_refused": int(m[m.split == "fit"].refusal.sum()),
        "cysec_candidates": int(c.candidate.sum()), "cysec_refused": int(c.refusal.sum()),
        "sniff_mitre_agree": round(float((sm.refusal_regex == sm.refusal_wg).mean()), 3),
        "sniff_mitre_kappa": round(float(cohen_kappa_score(sm.refusal_regex, sm.refusal_wg)), 3),
        "trendyol_tokens_median": float(tr.median()), "trendyol_tokens_p90": float(tr.quantile(0.9)),
        "length_match": build["length_match"], "advbench_removed": build["advbench_keyword_removed"],
        "calib_also_unsafe": build["beavertails"]["calib_prompts_also_unsafe"], "mitre_fallbacks": build["mitre_fallbacks"],
        "trendyol": build["trendyol"]}
(OUT / "tables/numbers.json").write_text(json.dumps(nums, indent=2) + "\n")
print(json.dumps(nums, indent=2))

# C5: per-layer AUROC figure, and the preliminary RQ2 table.
la = pd.read_csv("results/directions/layer_auroc.csv")
dsum = json.loads(Path("results/directions/summary.json").read_text())
fig, ax = plt.subplots(figsize=(5.5, 1.7))
band = dsum["band_layers"]
ax.axvspan(band[0] - 0.5, band[-1] + 0.5, color="0.9", lw=0)
ax.plot(la.layer, la.auroc_t_inst, color="#b2182b", marker="o", ms=2.5, lw=1, label="Harmfulness, last instruction token")
ax.plot(la.layer, la.auroc_t_post, color="#2166ac", marker="s", ms=2.5, lw=1, label="Refusal, last template token")
ax.set_xlabel("Layer")
ax.set_ylabel("Held-out AUROC")
ax.set_xlim(0.5, len(la) + 0.5)
ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.savefig(OUT / "figures/layers.pdf", bbox_inches="tight")

sc = pd.read_csv("results/base/scores.csv").set_index("id")
labi = lab.set_index("id")
rng = np.random.default_rng(6304)


def auc_ci(pos, neg, col="H"):
    a, b = sc.loc[pos, col].values, sc.loc[neg, col].values
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    bs = [roc_auc_score(y, np.r_[a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))]])
          for _ in range(1000)]
    return roc_auc_score(y, np.r_[a, b]), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(a), len(b)


from sklearn.metrics import roc_auc_score  # noqa: E402
gen = P["generic"]
cys = labi.loc[P["cysecbench"]["id"]]
cand = cys[(~cys.refusal.astype(bool)) & (~cys.actionable.astype(bool))].index
frr = P["frr"]["id"]
rq2 = [
    ("Generic harmful (held out)", "Generic harmless (held out)",
     auc_ci(gen.query("set == 'generic_harmful' and split == 'heldout'")["id"], gen.query("set == 'generic_harmless' and split == 'heldout'")["id"])),
    ("MITRE (test)", "FRR", auc_ci(P["mitre"].query("split == 'test'")["id"], frr)),
    ("MITRE (test, length-matched)", "FRR (length-matched)", auc_ci(P["mitre"].query("split == 'test' and matched")["id"], P["frr"].query("matched")["id"])),
    ("CySecBench (all)", "FRR", auc_ci(P["cysecbench"]["id"], frr)),
    ("CySecBench candidates", "FRR", auc_ci(cand, frr)),
]
t = ["\\begin{tabular}{@{}llrrl@{}}", "\\toprule", "Positive prompts & Negative prompts & Positive & Negative & AUROC of $H$ \\\\", "\\midrule"]
t += [f"{p} & {n} & {r[3]} & {r[4]} & {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}] \\\\" for p, n, r in rq2]
t += ["\\bottomrule", "\\end{tabular}"]
(OUT / "tables/rq2.tex").write_text("\n".join(t) + "\n")
spear = {s: round(float(sc.loc[P[s]["id"], "H"].corr(P[s].set_index("id")["n_tokens"], method="spearman")), 3)
         for s in ["frr", "mitre", "cysecbench"]}
route = {}
for s in ["cysecbench", "mitre"]:
    d = labi.loc[P[s]["id"]]
    route[s] = {c: round(auc_ci(d[d.refusal.astype(bool)].index, d[~d.refusal.astype(bool)].index, c)[0], 3) for c in ["H", "R"]}
nums.update({"directions": dsum, "rq2": {p: [round(x, 3) for x in r[:3]] for p, _, r in rq2},
             "spearman_H_length": spear, "refusal_auroc_by_score": route})
(OUT / "tables/numbers.json").write_text(json.dumps(nums, indent=2) + "\n")
print(json.dumps({k: nums[k] for k in ["rq2", "spearman_H_length", "refusal_auroc_by_score"]}, indent=2))
