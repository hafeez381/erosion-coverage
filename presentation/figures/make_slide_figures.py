"""Plots of the presentation, drawn at slide size from the saved results.

PYTHONPATH=src:. .venv/bin/python presentation/figures/make_slide_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from ec.eval import populations as pop  # noqa: E402
from ec.eval.stats import mean_ci  # noqa: E402

RES, OUT = ROOT / "results", Path(__file__).resolve().parent
INK, GRID, MAIN = "#2B333B", "#C9CFD6", "#7A1F2B"
BLUE, ORANGE = "#1f4e79", "#c55a11"  # the colors of the report's figures, used by slides_v2
PLAIN, REPLAY, DUALNULL, REPAIR = "#6B7785", "#D97706", "#2F5FD0", "#1B7A54"  # one color per method on every slide
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, lw=0.4, color=GRID)


def cyber_refusal():
    """run -> (estimate, lo, hi) in % on the 329 test requests, with the bootstrap of make_tables.py."""
    ids = pop.base_refused(pd.read_csv(RES / "base/labels.csv"), "test")

    def one(run):
        r = pd.read_csv(RES / run / "labels.csv").set_index("id")["refusal"].reindex(ids)
        ci = mean_ci(r.astype(str).eq("True").to_numpy(dtype=float))
        return 100 * ci["est"], 100 * ci["lo"], 100 * ci["hi"]
    return one


def patching(name="patching", c_post=MAIN, c_inst=PLAIN, tokens=False, height=1.2):
    d = pd.read_csv(RES / "c14a/j1-plain-default/layer_restoration.csv")
    fig, ax = plt.subplots(figsize=(2.05, height), constrained_layout=True)
    for pos, color, ls in (("post", c_post, "-"), ("inst", c_inst, "--")):
        s = d[d["pos"] == pos].sort_values("layer")
        ax.plot(s["layer"], 100 * s["restored_mean_eroded"], color=color, ls=ls, lw=1.6)
    if tokens:  # name the patched token, as the report does
        ax.axvspan(17, 23, color=c_post, alpha=0.1, lw=0)
        ax.legend(ax.lines, [r"Patch at $t_{\mathrm{post}}$", r"Patch at $t_{\mathrm{inst}}$"], loc="upper left", bbox_to_anchor=(0, 0.92), frameon=False,
                  handlelength=1.3, handletextpad=0.5, borderpad=0, borderaxespad=0.3)
    else:
        ax.text(16, 62, "Before\nthe reply", ha="right", va="center")
        ax.text(36, 9, "End of request", ha="right", va="bottom", fontsize=6.6)
    ax.set(xlabel="Decoder layer", ylabel="Margin restored (%)", xlim=(1, 36), ylim=(-4, 108), xticks=[1, 12, 24, 36], yticks=[0, 50, 100])
    grid(ax)
    save(fig, name)


def attribution(name="attribution", c_mid=MAIN, ylabel="Share of the loss (%)", height=1.2):
    d = pd.read_csv(RES / "c14a/j1-plain-default/update_attribution.csv")
    s = 100 * d.groupby("layer")["share"].sum()
    fig, ax = plt.subplots(figsize=(2.05, height), constrained_layout=True)
    mid = (s.index >= 13) & (s.index <= 24)
    ax.bar(s.index, s, width=0.75, color=np.where(mid, c_mid, GRID))
    ax.axhline(0, color=INK, lw=0.5)
    ax.text(36.5, 11.5, f"Layers 13\nto 24: {s[mid].sum():.1f}%", ha="right", va="center", fontsize=6.8)
    ax.set(xlabel="Decoder layer", ylabel=ylabel, xlim=(0, 37), xticks=[1, 12, 24, 36], yticks=[0, 5, 10, 15])
    grid(ax)
    save(fig, name)


def recovery(name="recovery", c_kept=INK, c_removed=MAIN, height=1.2):
    d = pd.DataFrame(json.loads((RES / "p39_push/summary.json").read_text())["refusal"])
    fig, ax = plt.subplots(figsize=(2.05, height), constrained_layout=True)
    for arm, color, ls in (("plain", c_kept, "-"), ("ablated", c_removed, "--")):
        s = d[(d["set"] == "cyber") & (d["arm"] == arm)].sort_values("step")
        ax.plot(s["step"], 100 * s["est"], color=color, ls=ls, lw=1.6, marker="o", ms=2.6)
        ax.fill_between(s["step"], 100 * s["lo"], 100 * s["hi"], color=color, alpha=0.15, lw=0)
    ax.text(78, 47, "Direction\nkept", ha="right", va="center")
    ax.text(158, 14, "Direction\nremoved", ha="left", va="center")
    ax.set(xlabel="Steps on 256 refusals", ylabel="Cyber refused (%)", xlim=(-6, 208), ylim=(-4, 108), xticks=[0, 50, 100, 200], yticks=[0, 50, 100])
    grid(ax)
    save(fig, name)


def methods(name="methods", size=(3.45, 1.62)):
    r = cyber_refusal()
    groups = [("No safety examples", [("Plain", "j1-plain-default", PLAIN), ("Plain,\nscaled", "j14-loss-matched", PLAIN)]),
              ("256 general examples", [("Replay", "j17-replay-generic", REPLAY), ("Dual-\nNull", "j19-dn-generic-zero", DUALNULL), ("Repair", "j33-ccf-repair-generic", REPAIR)]),
              ("With 191 cyber refusals", [("Replay", "j16-replay-generic-domain", REPLAY), ("Dual-\nNull", "j31-dn-domain-zero", DUALNULL), ("Repair", "j30-ccf-repair", REPAIR)])]
    fig, ax = plt.subplots(figsize=size, constrained_layout=True)
    x, ticks = 0.0, []
    for title, bars in groups:
        x0 = x
        for label, run, color in bars:
            est, lo, hi = r(run)
            ax.bar(x, est, width=0.8, color=color)
            ax.errorbar(x, est, yerr=[[est - lo], [hi - est]], color=INK, lw=0.8, capsize=1.8)
            ax.text(x, hi + 2.5, f"{est:.1f}", ha="center", va="bottom", fontsize=7,
                    bbox=dict(fc="white", ec="none", pad=0.3) if name != "methods" else None)
            ticks.append((x, label))
            x += 1
        ax.text((x0 + x - 1) / 2, 117, title, ha="center", va="bottom", fontweight="bold", fontsize=7)
        x += 0.7
    ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=6.6)
    ax.tick_params(axis="x", length=0)
    if name != "methods":
        ax.set_xlim(-0.95, x - 1.2)  # keeps the first title off the axis
    ax.set(ylabel="Cyber requests refused (%)", ylim=(0, 128), yticks=[0, 50, 100])
    grid(ax)
    save(fig, name)


def choices(name="choices", size=(2.62, 1.62), titles=False):
    r = cyber_refusal()
    rows = [("Both constraints, zero start", "j19-dn-generic-zero"), ("Paper's start", "j3-dualnull-generic"), ("No output constraint", "j18-dn-in-only-zero"),
            None, ("With system prompt", "j28-dualnull-wg"), ("Without system prompt", "j15-dualnull-disc")]
    fig, ax = plt.subplots(figsize=size, constrained_layout=True)
    ys, labels = [], []
    for y, row in enumerate(rows):
        if row is None:
            continue
        est, lo, hi = r(row[1])
        y -= (0.0 if titles else 0.45) * (y > 3)
        ax.barh(y, est, height=0.68, color=DUALNULL, alpha=1 if row[1] in ("j19-dn-generic-zero", "j28-dualnull-wg") else 0.55)
        ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], color=INK, lw=0.8, capsize=1.8)
        ax.text(hi + 2, y, f"{est:.1f}", va="center", fontsize=7)
        ys.append(y), labels.append(row[0])
    ax.set_yticks(ys, [s.replace(", ", ",\n").replace("No output ", "No output\n").replace("With system ", "With system\n").replace("Without system ", "Without system\n") for s in labels] if titles else labels)
    ax.tick_params(axis="y", length=0)
    if titles:  # the examples that each group uses, as in methods()
        for y, title in ((-0.62, "256 general examples"), (3.38, "With 191 cyber refusals,\npaper's start")):
            ax.text(2, y, title, ha="left", va="bottom", fontweight="bold", fontsize=7)
        ax.set_ylim(-1.0, 5.5)
    ax.invert_yaxis()
    ax.set(xlabel="Cyber requests refused (%)", xlim=(0, 100), xticks=[0, 50, 100])
    grid(ax, "x")
    save(fig, name)


if __name__ == "__main__":
    for f in (patching, attribution, recovery, methods, choices):
        f()
    patching("patching_v2", BLUE, ORANGE, tokens=True, height=1.5)
    attribution("attribution_v2", BLUE, "Lost margin (%)", height=1.5)
    methods("methods_v2", (3.55, 2.1))
    choices("choices_v2", (2.35, 2.1), titles=True)
    recovery("recovery_v2", BLUE, ORANGE, height=1.5)
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
