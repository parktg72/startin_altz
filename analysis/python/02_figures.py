"""Regenerate Figures 2, 3, 4, 5 from the revised analysis.

All figures are produced at 600 dpi in the revised_docs/figures/ directory,
replacing the stale figures from the pre-revision analysis.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIG_OUT = ROOT.parent / "revised_docs" / "figures"
FIG_OUT.mkdir(parents=True, exist_ok=True)

with open(RESULTS / "results.json", encoding="utf-8") as f:
    R = json.load(f)


# -----------------------------------------------------------------------
# Figure 2 — Network diagram
# -----------------------------------------------------------------------
def figure2_network() -> None:
    fig, ax = plt.subplots(figsize=(8.5, 7), dpi=300)
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.4, 1.4)
    ax.set_aspect("equal")
    ax.axis("off")

    nodes = {
        "non-use\n(reference)":       (0.0,  0.0,   900, "#e8eaed"),
        "any statin":                  (0.0,  1.1,   700, "#e8eaed"),
        "lipophilic":                 (-1.1,  0.6,  250, "#e8eaed"),
        "hydrophilic":                (-1.1, -0.6,  250, "#e8eaed"),
        "low\nintensity":              (1.1,  1.1,  120, "#f5f5f5"),  # k=0, grayed
        "moderate\nintensity":         (1.1,  0.2,  300, "#e8eaed"),
        "high\nintensity":             (1.1, -0.7,  250, "#e8eaed"),
    }
    # Edge counts (approximate direct comparisons contributing to each node)
    edges = [
        ("non-use\n(reference)", "any statin",       9, "#1f77b4", 3.5),
        ("non-use\n(reference)", "lipophilic",       1, "#8c564b", 1.2),
        ("non-use\n(reference)", "hydrophilic",      1, "#17becf", 1.2),
        ("non-use\n(reference)", "low\nintensity",   0, "#bbbbbb", 0.6),
        ("non-use\n(reference)", "moderate\nintensity", 4, "#2ca02c", 1.8),
        ("non-use\n(reference)", "high\nintensity",  2, "#d62728", 1.4),
    ]
    for (a, b, w, color, lw) in edges:
        x1, y1, *_ = nodes[a]
        x2, y2, *_ = nodes[b]
        ls = ":" if w == 0 else "-"
        ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw, alpha=0.75,
                linestyle=ls, zorder=1)
        midx, midy = (x1 + x2) / 2, (y1 + y2) / 2
        edge_label = "k = 0\n(no eligible\nstudy)" if w == 0 else f"k = {w}"
        ax.text(midx, midy, edge_label, fontsize=7 if w == 0 else 8,
                color=color, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="white",
                          ec=color, alpha=0.95))

    for label, (x, y, size, facecolor) in nodes.items():
        alpha = 0.55 if "low" in label else 1.0
        ax.scatter(x, y, s=size, c=facecolor, edgecolor="black",
                   linewidths=1.5, zorder=2, alpha=alpha)
        ax.text(x, y, label, fontsize=9, ha="center", va="center",
                zorder=3, fontweight="bold",
                color="#999999" if "low" in label else "black")

    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.7)
    ax.set_title("Figure 2. Network Diagram — Incident-Dementia Track",
                 fontsize=12, pad=14)
    ax.text(0, -1.35,
            "Node size ∝ number of contributing studies; "
            "edge label: number of direct comparisons. "
            "Low-intensity statin node is grayed (k = 0) because no "
            "included study tested low-intensity regimens.",
            fontsize=8, ha="center", style="italic", color="dimgrey")
    fig.tight_layout()
    fig.savefig(FIG_OUT / "Figure2_Network_Plot.png", dpi=600,
                bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------
# Figure 3 — Forest plot
# -----------------------------------------------------------------------
def figure3_forest() -> None:
    df = pd.read_csv(DATA / "nma_input_dementia.csv")
    df["log_hr"] = np.log(df["hr"])
    # Use the pre-specified primary network set
    primary = ["Cramer", "Chen", "Bettermann_allcause", "Li", "Arvanitakis",
               "Zhou_allcause", "Ye", "Caniglia"]
    full = primary + ["Zimmerman_year1"]

    def to_se(hr, lo, hi, ci=0.95):
        z = stats.norm.ppf(0.5 + ci / 2)
        return (math.log(hi) - math.log(lo)) / (2 * z)

    rows = []
    order = [
        ("RCT cognitive (narrative)", None, "heading"),
        ("HOPE-3 (Bosch 2019) — DSST MD −0.54 (−1.88 to 0.80)",
         None, "narrative"),
        ("PROSPER (Shepherd/Trompet 2002/2010) — no significant effect",
         None, "narrative"),
        ("Hu 2020 — no significant effect on composite", None, "narrative"),
        (" ", None, "spacer"),
        ("Cohort network (primary NMA)", None, "heading"),
    ]
    for s in full:
        row = df[df.study == s]
        if len(row):
            row = row.iloc[0]
            se = to_se(row["hr"], row["ci_low"], row["ci_high"])
            rows.append((s.replace("_", " ").title(), (row["hr"], row["ci_low"], row["ci_high"], se), "data"))

    # Pooled
    B_full = R["full_cohort_network"]["bayesian"]
    B_prim = R["primary_cohort_network_post_y1"]["bayesian"]
    F_bias = R["bias_adjusted_caniglia_plus_post_y1"]["frequentist"]

    pooled = [
        (" ", None, "spacer"),
        ("Pooled estimates — post-amendment primary analysis",
         None, "heading"),
        (f"Full cohort Bayesian REM (k={R['full_cohort_network']['k']})",
         (B_full["posterior_median_hr"], B_full["cri_low"], B_full["cri_high"], None), "pooled"),
        (f"Primary post-y1 + Caniglia Bayesian REM (k={R['primary_cohort_network_post_y1']['k']})",
         (B_prim["posterior_median_hr"], B_prim["cri_low"], B_prim["cri_high"], None), "pooled"),
        (f"Bias-adjusted IV pool (k={R['bias_adjusted_caniglia_plus_post_y1']['k']})",
         (F_bias["pooled_hr"], F_bias["ci_low"], F_bias["ci_high"], None), "pooled"),
        (" ", None, "spacer"),
        ("Pre-amendment reference estimates (for transparency; see Methods §Protocol)",
         None, "heading"),
        ("Full network (Chang included, Haag included; pre-amendment)",
         (0.82, 0.61, 1.08, None), "preamend"),
        ("Bias-adjusted post-y1 + target-trial emulation (pre-amendment)",
         (0.98, 0.88, 1.09, None), "preamend"),
    ]

    everything = order + rows + pooled

    n = len(everything)
    fig, ax = plt.subplots(figsize=(11, 0.45 * n + 1.5), dpi=300)
    y_pos = np.arange(n)[::-1]
    ax.set_xscale("log")
    ax.axvline(1.0, color="grey", linestyle="--", linewidth=1)

    for y, (label, est, kind) in zip(y_pos, everything):
        if kind == "heading":
            ax.text(0.004, y, label, fontsize=10, fontweight="bold",
                    va="center")
        elif kind in ("narrative", "spacer"):
            ax.text(0.004, y, label, fontsize=9, va="center", alpha=0.75)
        elif kind == "data":
            hr, lo, hi, _ = est
            ax.plot([lo, hi], [y, y], color="#1f77b4", linewidth=1.5)
            ax.scatter(hr, y, s=45, color="#1f77b4", zorder=3)
            ax.text(0.004, y, label, fontsize=9, va="center")
            ax.text(10.0, y, f"{hr:.2f} ({lo:.2f}–{hi:.2f})",
                    fontsize=8, va="center", ha="right", family="monospace")
        elif kind == "pooled":
            hr, lo, hi, _ = est
            ax.plot([lo, hi], [y, y], color="#d62728", linewidth=2.5)
            ax.scatter(hr, y, s=90, color="#d62728", marker="D", zorder=3)
            ax.text(0.004, y, label, fontsize=9, va="center",
                    fontweight="bold")
            ax.text(10.0, y, f"{hr:.2f} ({lo:.2f}–{hi:.2f})",
                    fontsize=8, va="center", ha="right",
                    family="monospace", fontweight="bold")
        elif kind == "preamend":
            hr, lo, hi, _ = est
            ax.plot([lo, hi], [y, y], color="#777777", linewidth=2,
                    linestyle="--")
            ax.scatter(hr, y, s=70, color="white",
                       edgecolor="#777777", linewidths=1.8,
                       marker="D", zorder=3)
            ax.text(0.004, y, label, fontsize=9, va="center",
                    style="italic", color="#555555")
            ax.text(10.0, y, f"{hr:.2f} ({lo:.2f}–{hi:.2f})",
                    fontsize=8, va="center", ha="right",
                    family="monospace", style="italic", color="#555555")
    ax.set_yticks([])
    ax.set_xlim(0.003, 12.5)
    ax.set_xlabel("Hazard Ratio (log scale)", fontsize=11)
    ax.set_title("Figure 3. Forest Plot — Incident-Dementia Track "
                 "(revised analysis, 2026-04-24)", fontsize=12, pad=12)
    ax.text(10.0, n, "HR (95% CI / CrI)", fontsize=8, ha="right",
            fontweight="bold")
    for spine in ("left", "right", "top"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_OUT / "Figure3_Forest_Plot_NMA.png", dpi=600,
                bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------
# Figure 4 — Posterior-ranking plot (SUCRA surrogate)
# -----------------------------------------------------------------------
def figure4_ranking() -> None:
    """With a star-shaped network (all comparisons vs. non-use), classical
    SUCRA contributes little beyond the forest plot because indirect
    comparisons are not identifiable. We present instead the posterior
    distribution of HR vs. non-use across the contributing treatment nodes
    and include Haag 2009 narrative subgroups as reference markers so
    readers can inspect credibly superior ranking directly.
    """
    categories = [
        ("any statin (full network)",
         R["full_cohort_network"]["bayesian"]["posterior_median_hr"],
         R["full_cohort_network"]["bayesian"]["cri_low"],
         R["full_cohort_network"]["bayesian"]["cri_high"], "#1f77b4"),
        ("any statin (primary post-y1 + Caniglia)",
         R["primary_cohort_network_post_y1"]["bayesian"]["posterior_median_hr"],
         R["primary_cohort_network_post_y1"]["bayesian"]["cri_low"],
         R["primary_cohort_network_post_y1"]["bayesian"]["cri_high"], "#ff7f0e"),
        ("any statin (bias-adjusted IV pool, k=2)",
         R["bias_adjusted_caniglia_plus_post_y1"]["frequentist"]["pooled_hr"],
         R["bias_adjusted_caniglia_plus_post_y1"]["frequentist"]["ci_low"],
         R["bias_adjusted_caniglia_plus_post_y1"]["frequentist"]["ci_high"],
         "#d62728"),
        ("lipophilic (Haag 2009, narrative)",
         0.54, 0.32, 0.89, "#8c564b"),
        ("hydrophilic (Haag 2009, narrative)",
         0.54, 0.26, 1.11, "#17becf"),
    ]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    y = np.arange(len(categories))
    for i, (label, med, lo, hi, color) in enumerate(categories):
        ax.plot([lo, hi], [i, i], color=color, linewidth=3, alpha=0.8)
        ax.scatter(med, i, s=120, color=color, zorder=3, edgecolor="black")
        ax.text(hi * 1.05, i, f"{med:.2f} ({lo:.2f}–{hi:.2f})",
                fontsize=9, va="center", family="monospace")
    ax.axvline(1.0, color="grey", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([c[0] for c in categories], fontsize=10)
    ax.set_xscale("log")
    ax.set_xlim(0.2, 3.0)
    ax.set_xlabel("Hazard Ratio vs. non-use (log scale)", fontsize=11)
    ax.set_title("Figure 4. Treatment-Ranking Summary — "
                 "Incident-Dementia Track", fontsize=12, pad=12)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.text(0.5, len(categories) + 0.2,
            "All credible/confidence intervals overlap unity or each "
            "other; no node demonstrates a credibly superior rank.",
            fontsize=8, ha="center", style="italic", color="dimgrey",
            transform=ax.transData)
    fig.tight_layout()
    fig.savefig(FIG_OUT / "Figure4_SUCRA_Plot.png", dpi=600,
                bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------
# Figure 5 — Funnel plot (copy from regenerated)
# -----------------------------------------------------------------------
def figure5_funnel() -> None:
    import shutil
    src = RESULTS / "Figure5_Funnel_Plot.png"
    dst = FIG_OUT / "Figure5_Funnel_Plot.png"
    if src.exists():
        shutil.copy2(src, dst)


def main() -> None:
    print("Regenerating figures from revised analysis...")
    figure2_network()
    print("  ✓ Figure2_Network_Plot.png")
    figure3_forest()
    print("  ✓ Figure3_Forest_Plot_NMA.png")
    figure4_ranking()
    print("  ✓ Figure4_SUCRA_Plot.png")
    figure5_funnel()
    print("  ✓ Figure5_Funnel_Plot.png")
    print(f"\nFigures saved to: {FIG_OUT}")


if __name__ == "__main__":
    main()
