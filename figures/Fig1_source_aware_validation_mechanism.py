"""
Figure 1: source-aware validation mechanism for RC column ductility ML.

Core conclusion:
Pooled RC-column experiments are hierarchical; random splits mix campaigns
between train and test, whereas grouped splits test cross-campaign transfer.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


OUT = Path(__file__).resolve().parent


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 7,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def panel_label(ax, label: str) -> None:
    ax.text(-0.05, 1.04, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def draw_rc_column(ax) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_label(ax, "a")
    ax.set_title("Mechanistic variables", loc="left", fontsize=8, pad=4)

    # Column body and confined core.
    ax.add_patch(Rectangle((0.40, 0.15), 0.20, 0.68, facecolor="#d9d9d9", edgecolor="#555555", lw=1.1))
    ax.add_patch(Rectangle((0.435, 0.20), 0.13, 0.58, facecolor="#f2f2f2", edgecolor="#7f7f7f", lw=0.8))
    for y in np.linspace(0.24, 0.74, 6):
        ax.plot([0.435, 0.565], [y, y], color="#4c78a8", lw=1.0)
    for x in [0.455, 0.545]:
        ax.plot([x, x], [0.22, 0.76], color="#b2182b", lw=1.2)

    # Axial load and cyclic displacement arrows.
    ax.add_patch(FancyArrowPatch((0.50, 0.97), (0.50, 0.84), arrowstyle="-|>", mutation_scale=10, lw=1.0, color="#222222"))
    ax.text(0.53, 0.91, "P", fontsize=8, va="center")
    ax.add_patch(FancyArrowPatch((0.25, 0.55), (0.39, 0.55), arrowstyle="<->", mutation_scale=9, lw=1.0, color="#1b9e77"))
    ax.text(0.16, 0.56, "cyclic\nlateral drift", fontsize=6.5, ha="center", va="center", color="#1b9e77")

    # Feature labels.
    labels = [
        ("axial ratio n", 0.72, 0.77),
        ("shear span L/h", 0.72, 0.64),
        ("confinement", 0.72, 0.50),
        ("rho_l f_y/f'_c", 0.72, 0.36),
        ("size effect", 0.72, 0.22),
    ]
    for text, x, y in labels:
        ax.plot([0.60, x - 0.03], [y, y], color="#777777", lw=0.7)
        ax.text(x, y, text, fontsize=6.6, va="center")
    ax.text(0.50, 0.06, r"target: displacement ductility $\mu_\delta$", ha="center", fontsize=6.8)


def draw_campaign_hierarchy(ax) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_label(ax, "b")
    ax.set_title("Specimens are nested within campaigns", loc="left", fontsize=8, pad=4)
    rng = np.random.default_rng(7)
    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756", "#72b7b2"]
    centers = [(0.18, 0.72), (0.50, 0.72), (0.82, 0.72), (0.30, 0.34), (0.64, 0.34)]
    counts = [6, 5, 7, 5, 6]
    for i, ((cx, cy), n) in enumerate(zip(centers, counts)):
        ax.add_patch(FancyBboxPatch((cx - 0.12, cy - 0.12), 0.24, 0.24, boxstyle="round,pad=0.02,rounding_size=0.025",
                                    facecolor="#f7f7f7", edgecolor="#bdbdbd", lw=0.8))
        pts = rng.normal(loc=(cx, cy), scale=(0.045, 0.040), size=(n, 2))
        ax.scatter(pts[:, 0], pts[:, 1], s=16, color=colors[i % len(colors)], edgecolor="white", lw=0.35, zorder=3)
        ax.text(cx, cy - 0.155, f"campaign {i+1}", ha="center", fontsize=6.3, color="#555555")
    ax.text(0.04, 0.03, "79 labelled specimens\n16 campaigns\nICC(1) = 0.501", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff7ec", ec="#f58518", lw=0.8), zorder=5)


def draw_split_protocols(ax) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_label(ax, "c")
    ax.set_title("Validation unit changes the question", loc="left", fontsize=8, pad=4)
    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]

    def split_block(y0, title, grouped: bool):
        ax.text(0.03, y0 + 0.29, title, fontsize=7.2, fontweight="bold")
        ax.add_patch(Rectangle((0.05, y0), 0.40, 0.22, facecolor="#f7f7f7", edgecolor="#999999", lw=0.8))
        ax.add_patch(Rectangle((0.55, y0), 0.40, 0.22, facecolor="#f7f7f7", edgecolor="#999999", lw=0.8))
        ax.text(0.25, y0 + 0.235, "train", ha="center", fontsize=6.5)
        ax.text(0.75, y0 + 0.235, "test", ha="center", fontsize=6.5)
        rng = np.random.default_rng(11 if grouped else 10)
        if grouped:
            train_colors = colors[:2]
            test_colors = colors[2:]
        else:
            train_colors = colors
            test_colors = colors
        for side, x0, cs in [("train", 0.07, train_colors), ("test", 0.57, test_colors)]:
            for i, c in enumerate(cs):
                px = x0 + 0.05 + 0.07 * i + rng.normal(0, 0.006, 4)
                py = y0 + 0.06 + rng.random(4) * 0.10
                ax.scatter(px, py, s=12, color=c, edgecolor="white", lw=0.3)
        note = "same campaigns leak across split" if not grouped else "unseen campaigns held out"
        ax.text(0.50, y0 - 0.045, note, fontsize=6.3, ha="center", color="#555555")

    split_block(0.58, "Random K-fold", grouped=False)
    split_block(0.16, "Grouped / LOGO", grouped=True)


def draw_evidence(ax) -> None:
    ax.set_title("Evidence boundary", loc="left", fontsize=8, pad=4)
    panel_label(ax, "d")
    models = ["HistGBDT\nrandom", "HistGBDT\ngrouped", "LASSO alpha1\nall features"]
    values = [0.251, -0.147, 0.181]
    colors = ["#4c78a8", "#b2182b", "#1b9e77"]
    y = np.arange(len(models))[::-1]
    ax.axvline(0, color="#b2182b", ls="--", lw=0.9)
    ax.scatter(values, y, s=42, color=colors, zorder=3)
    for xv, yy in zip(values, y):
        ax.plot([0, xv], [yy, yy], color="#9e9e9e", lw=1.2, zorder=1)
        ax.text(xv + (0.03 if xv >= 0 else -0.03), yy, f"{xv:+.3f}", va="center",
                ha="left" if xv >= 0 else "right", fontsize=6.7)
    ax.set_yticks(y)
    ax.set_yticklabels(models)
    ax.tick_params(axis="y", labelsize=6.2)
    ax.set_xlabel(r"$R^2$")
    ax.set_xlim(-0.24, 0.34)
    ax.set_ylim(-0.65, len(models) - 0.35)
    ax.text(0.02, 0.06, "Positive point estimates\nremain uncertainty-limited", transform=ax.transAxes,
            fontsize=6.6, bbox=dict(boxstyle="round,pad=0.25", fc="#f7f7f7", ec="#bdbdbd", lw=0.7))


def main() -> None:
    setup_style()
    fig = plt.figure(figsize=(9.2, 5.2), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[0.95, 1.15, 0.95], height_ratios=[1.0, 1.0])
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1:])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[1, 2])

    draw_rc_column(ax_a)
    draw_campaign_hierarchy(ax_b)
    draw_split_protocols(ax_c)
    draw_evidence(ax_d)

    fig.suptitle("Source-aware validation for hierarchical RC-column ductility data", fontsize=9.5, y=1.02)
    stem = OUT / "Fig1_source_aware_validation_mechanism_redesign"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
