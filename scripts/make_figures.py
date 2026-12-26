"""Generate vector PDF figures for the final report in Times body font.

PYTHONPATH=src .venv/bin/python scripts/make_figures.py --out reports/final/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Shared publication style matching NeurIPS Times serif body text (8-9 pt, natural 5.5 in width)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#1f4e79"
ORANGE = "#c55a11"
GRAY = "#595959"


def fig_loc_attrib(res: Path, out: Path) -> None:
    """Two-panel figure: (a) cross-model residual patching, (b) integrated-gradients share per layer."""
    lr = pd.read_csv(res / "c14a/j1-plain-default/layer_restoration.csv")
    ua = pd.read_csv(res / "c14a/j1-plain-default/update_attribution.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.30, 1.98), constrained_layout=True)

    # Panel (a): Residual patching restoration
    inst = lr[lr["pos"] == "inst"].sort_values("layer")
    post = lr[lr["pos"] == "post"].sort_values("layer")
    ax1.plot(post["layer"], 100.0 * post["restored_mean_eroded"], color=BLUE, lw=1.4, label=r"Patch at $t_{\mathrm{post}}$")
    ax1.plot(inst["layer"], 100.0 * inst["restored_mean_eroded"], color=ORANGE, lw=1.3, ls="--", label=r"Patch at $t_{\mathrm{inst}}$")
    ax1.axvspan(17, 23, color=BLUE, alpha=0.08, lw=0)
    ax1.set_xlabel("Decoder layer")
    ax1.set_ylabel("Margin restored (%)")
    ax1.set_xlim(1, 36)
    ax1.set_ylim(-5, 108)
    ax1.set_xticks([1, 6, 12, 18, 24, 30, 36])
    ax1.grid(axis="y", ls=":", lw=0.5, alpha=0.5)
    ax1.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.96))
    ax1.text(-0.16, 1.05, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=9.0, va="bottom")

    # Panel (b): Integrated-gradients share by layer (MLP vs Attention)
    mlp_mods = {"gate_proj", "up_proj", "down_proj"}
    ua["kind"] = ua["module"].map(lambda m: "MLP" if m in mlp_mods else "Attention")
    piv = ua.pivot_table(index="layer", columns="kind", values="share", aggfunc="sum").reindex(range(1, 37)).fillna(0.0)
    layers = piv.index.values
    mlp_pct = 100.0 * piv["MLP"].values
    attn_pct = 100.0 * piv["Attention"].values

    ax2.bar(layers, mlp_pct, color=BLUE, width=0.72, label="MLP")
    bottom_pos = np.maximum(mlp_pct, 0.0)
    bottom_neg = np.minimum(mlp_pct, 0.0)
    ax2.bar(layers, np.maximum(attn_pct, 0.0), bottom=bottom_pos, color=ORANGE, width=0.72, label="Attention")
    ax2.bar(layers, np.minimum(attn_pct, 0.0), bottom=bottom_neg, color=ORANGE, width=0.72)
    ax2.axhline(0.0, color=GRAY, lw=0.6)
    ax2.set_xlabel("Decoder layer")
    ax2.set_ylabel("Share of lost margin (%)")
    ax2.set_xlim(0.2, 36.8)
    ax2.set_ylim(-2.8, 16.0)
    ax2.set_xticks([1, 6, 12, 18, 24, 30, 36])
    ax2.grid(axis="y", ls=":", lw=0.5, alpha=0.5)
    ax2.legend(frameon=False, loc="upper right", handlelength=1.4, bbox_to_anchor=(1.0, 0.99))
    ax2.text(-0.16, 1.05, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=9.0, va="bottom")

    fig.savefig(out / "loc_attrib.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_push_recovery(res: Path, out: Path) -> None:
    """Two-panel figure: refusal-only training from plain LoRA on (a) cybersecurity, (b) harmless prompts."""
    s = json.loads((res / "p39_push/summary.json").read_text())["refusal"]
    df = pd.DataFrame(s)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.30, 1.98), constrained_layout=True)

    panels = [
        (ax1, "cyber", "Base-refused CySecBench (%)", "(a)", (-3, 100), "upper left"),
        (ax2, "harmless", "Generic harmless refused (%)", "(b)", (-2, 40), "upper left"),
    ]
    styles = [
        ("plain", "Direction present", BLUE, "-", "o"),
        ("ablated", "Direction removed", ORANGE, "--", "s"),
    ]
    for ax, set_name, ylabel, tag, ylim, leg_loc in panels:
        for arm, label, color, ls, marker in styles:
            sub = df[(df["set"] == set_name) & (df["arm"] == arm)].sort_values("step")
            steps = sub["step"].values
            est = 100.0 * sub["est"].values
            lo = 100.0 * sub["lo"].values
            hi = 100.0 * sub["hi"].values
            ax.plot(steps, est, color=color, ls=ls, marker=marker, ms=3.4, lw=1.4, label=label)
            ax.fill_between(steps, lo, hi, color=color, alpha=0.14, lw=0)
        ax.set_xlabel("Refusal-only training steps")
        ax.set_ylabel(ylabel)
        ax.set_xlim(-5, 208)
        ax.set_ylim(*ylim)
        ax.set_xticks([0, 25, 50, 100, 150, 200])
        ax.grid(axis="y", ls=":", lw=0.5, alpha=0.5)
        ax.text(-0.16, 1.05, tag, transform=ax.transAxes, fontweight="bold", fontsize=9.0, va="bottom")

    ax1.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.98))
    fig.savefig(out / "push_recovery.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/final/figures")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    res = ROOT / "results"
    fig_loc_attrib(res, out)
    fig_push_recovery(res, out)
    print("wrote", sorted(p.name for p in out.glob("*.pdf")))


if __name__ == "__main__":
    main()
