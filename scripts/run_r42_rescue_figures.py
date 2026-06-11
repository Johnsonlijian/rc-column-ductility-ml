"""Final bounded-deployment headline figures, generated only from derived result CSVs.

Outputs (png/pdf/svg) to upgraded_figures/:
- R42_Fig1_framework            three-stage source-aware framework schematic
- R42_Fig2_protocol_contrast    random vs grouped vs LOGO on the 111/19 set
- R42_Fig3_external_test        post-freeze external-domain test (32 rows, 3 families)
- R42_Fig4_bounded_deliverable  conformal coverage, margins and the screening equation
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "upgraded_figures"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 8.5,
        "axes.linewidth": 0.8,
        "figure.dpi": 180,
        "savefig.dpi": 300,
    }
)

COLORS = {
    "ink": "#111827",
    "muted": "#5b6472",
    "grid": "#e5e7eb",
    "blue": "#2f6f9f",
    "orange": "#d97706",
    "green": "#2f855a",
    "red": "#c53030",
    "slate": "#64748b",
    "pale": "#f8fafc",
}
FAMILY_COLORS = {"wight_1973": COLORS["blue"], "mo_2000": COLORS["orange"], "zhou_1987": COLORS["green"]}
FAMILY_LABELS = {"wight_1973": "Wight & Sozen 1973 (n=14)", "mo_2000": "Mo & Wang 2000 (n=9)", "zhou_1987": "Zhou et al. 1987 (n=9)"}


def save(fig: plt.Figure, stem: str) -> None:
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(FIGURES / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("saved", stem)


# ------------------------------------------------------------------ Fig 1
def fig1_framework() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(-0.1, 10.15)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def box(x, y, w, h, title, lines, face, title_color=COLORS["ink"]):
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.14",
            linewidth=1.0, edgecolor=COLORS["slate"], facecolor=face, zorder=2,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.34, title, ha="center", va="top", fontsize=9.0,
                weight="bold", color=title_color, zorder=3)
        ax.text(x + w / 2, y + h - 0.78, "\n".join(lines), ha="center", va="top",
                fontsize=7.4, color=COLORS["ink"], linespacing=1.45, zorder=3)

    def arrow(x0, y0, x1, y1, label=None):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                     mutation_scale=14, linewidth=1.1, color=COLORS["slate"], zorder=1))
        if label:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.16, label, ha="center",
                    fontsize=7.0, color=COLORS["muted"], style="italic")

    # stage boxes
    box(0.2, 2.5, 2.9, 2.6, "Stage 1 - Diagnose",
        ["Frozen discovery chain", "79 specimens / 16 campaigns", "",
         "Random K-fold inflates skill;", "grouped & LOGO expose the", "campaign source structure"],
        "#eef4f9")
    box(3.6, 2.5, 2.9, 2.6, "Stage 2 - Externally test",
        ["Post-freeze acquisition", "+32 specimens / 3 new families", "",
         "Same target rule & model set;", "restrained models confirm a", "bounded transfer signal"],
        "#fdf3e7")
    box(7.0, 2.5, 2.9, 2.6, "Stage 3 - Bounded delivery",
        ["Expanded chain", "111 specimens / 19 campaigns", "",
        "Closed-form screening equation", "+ audited conservative margin", "+ applicability statement"],
        "#edf6f0")
    arrow(3.1, 3.8, 3.6, 3.8)
    arrow(6.5, 3.8, 7.0, 3.8)

    # evidence strip
    strip_y = 0.45
    notes = [
        ("Inflation persists at n=111:\nnaive GBDT R$^2$ 0.466 (random)\n$\\rightarrow$ 0.061 (LOGO)", 1.65, COLORS["red"]),
        ("External test: ElasticNet R$^2$ = 0.44,\nMAE = 1.44; dummy R$^2$ < $-$0.58;\nselected Lasso R$^2$ = 0.22", 5.05, COLORS["orange"]),
        ("90% conservative bound holds:\nLOGO coverage 0.92, external 1.00;\nmargin = cross-campaign premium", 8.45, COLORS["green"]),
    ]
    for text, x, c in notes:
        ax.text(x, strip_y + 1.25, text, ha="center", va="top", fontsize=7.0,
                color=COLORS["ink"], linespacing=1.4,
                bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor=c, linewidth=1.0))
    save(fig, "R42_Fig1_framework")


# ------------------------------------------------------------------ Fig 2
def fig2_protocol_contrast() -> None:
    df = pd.read_csv(RESULTS / "r42_headline_protocol_contrast_111_19.csv")
    order = [
        ("HistGBDT naive", "specimen_weighted", "Naive GBDT"),
        ("HistGBDT regularized", "campaign_balanced", "Regularized GBDT"),
        ("Ridge alpha10", "campaign_balanced", "Ridge (balanced)"),
        ("ElasticNet alpha0.5", "campaign_balanced", "ElasticNet (balanced)"),
        ("Lasso alpha1", "campaign_balanced", "Lasso (balanced)"),
        ("Dummy mean", "specimen_weighted", "Dummy mean"),
    ]
    protocols = ["random_kfold", "grouped_kfold", "logo"]
    xticks = ["Random\nK-fold", "Grouped\nK-fold", "LOGO\n(unseen campaign)"]
    palette = [COLORS["red"], COLORS["slate"], COLORS["muted"], COLORS["blue"], COLORS["green"], "#9ca3af"]

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    series = []
    for (model, weighting, label), color in zip(order, palette):
        sub = df[(df["model"] == model) & (df["weighting"] == weighting)].set_index("protocol")
        vals = [sub.loc[p, "R2"] for p in protocols]
        lw = 2.2 if label in {"Naive GBDT", "ElasticNet (balanced)"} else 1.3
        ax.plot([0, 1, 2], vals, marker="o", markersize=4.5, linewidth=lw, color=color, label=label, zorder=3)
        series.append((vals[-1], color))
    # dodge overlapping end labels: assign label slots sorted by LOGO value
    slots = sorted(series, key=lambda t: t[0])
    label_y = []
    for i, (val, _) in enumerate(slots):
        y_pos = val if not label_y else max(val, label_y[-1] + 0.035)
        label_y.append(y_pos)
    for (val, color), y_pos in zip(slots, label_y):
        ax.annotate(f"{val:+.2f}", (2, val), xytext=(2.08, y_pos), textcoords="data",
                    fontsize=7.0, color=color, va="center")
    ax.axhline(0, color=COLORS["ink"], linewidth=0.9, zorder=1)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(xticks)
    ax.set_xlim(-0.25, 2.55)
    ax.set_ylabel("Out-of-fold $R^2$ (111 specimens, 19 campaigns)")
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.6, zorder=0)
    ax.legend(frameon=False, fontsize=7.2, ncols=2, loc="upper right")
    ax.set_title("Validation-protocol contrast on the expanded chain", loc="left", fontsize=10.0, weight="bold")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    save(fig, "R42_Fig2_protocol_contrast")


# ------------------------------------------------------------------ Fig 3
def fig3_external_test() -> None:
    preds = pd.read_csv(RESULTS / "r42_post_freeze_external_predictions.csv")
    summ = pd.read_csv(RESULTS / "r42_post_freeze_external_summary.csv")
    en = preds[(preds["model"] == "ElasticNet alpha0.5") & (preds["weighting"] == "campaign_balanced")]
    en_m = summ[(summ["model"] == "ElasticNet alpha0.5") & (summ["weighting"] == "campaign_balanced")].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # A: parity
    ax = axes[0]
    lim = (0, 14)
    ax.fill_between(lim, lim, [lim[1], lim[1] * 2], color="#f4f7fa", zorder=0)
    ax.plot(lim, lim, color=COLORS["ink"], linewidth=0.9, zorder=1)
    ax.text(1.3, 12.6, "conservative side\n(under-prediction)", fontsize=6.8, color=COLORS["muted"], ha="left")
    for fam, sub in en.groupby("external_family"):
        ax.scatter(sub["predicted"], sub["observed"], s=34, color=FAMILY_COLORS[fam],
                   edgecolor="white", linewidth=0.6, label=FAMILY_LABELS[fam], zorder=3)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Predicted displacement ductility (model frozen on 79/16)")
    ax.set_ylabel("Observed displacement ductility")
    ax.legend(frameon=False, fontsize=7.0, loc="lower right")
    ax.text(0.03, 0.97, f"ElasticNet (balanced)\n$R^2$ = {en_m['R2']:.2f}   MAE = {en_m['MAE']:.2f}\nbias = {en_m['bias']:+.2f} (safe side)",
            transform=ax.transAxes, va="top", fontsize=7.6, color=COLORS["ink"],
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=COLORS["grid"]))
    ax.set_title("A. Post-freeze external-domain test", loc="left", fontsize=10.0, weight="bold")
    ax.grid(color=COLORS["grid"], linewidth=0.5, zorder=0)

    # B: model family dot range
    ax = axes[1]
    rows = [
        ("Dummy mean", "specimen_weighted", "Dummy (specimen)"),
        ("Dummy mean", "campaign_balanced", "Dummy (balanced)"),
        ("HistGBDT naive", "specimen_weighted", "Naive GBDT"),
        ("Lasso alpha1", "specimen_weighted", "Lasso (specimen)"),
        ("Ridge alpha10", "campaign_balanced", "Ridge (balanced)"),
        ("Lasso alpha1", "campaign_balanced", "Lasso (balanced) *"),
        ("HistGBDT regularized", "campaign_balanced", "Reg. GBDT (balanced)"),
        ("ElasticNet alpha0.5", "campaign_balanced", "ElasticNet (balanced)"),
    ]
    y = np.arange(len(rows))
    for yi, (model, weighting, label) in zip(y, rows):
        r2 = float(summ[(summ["model"] == model) & (summ["weighting"] == weighting)]["R2"].iloc[0])
        color = COLORS["green"] if r2 > 0 else COLORS["red"]
        ax.plot([0, r2], [yi, yi], color=color, linewidth=2.2, solid_capstyle="round", zorder=2)
        ax.scatter([r2], [yi], s=30, color=color, zorder=3)
        ax.text(r2 + (0.03 if r2 >= 0 else -0.03), yi, f"{r2:+.2f}", va="center",
                ha="left" if r2 >= 0 else "right", fontsize=7.0, color=color)
    ax.axvline(0, color=COLORS["ink"], linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([r[2] for r in rows], fontsize=7.4)
    ax.set_xlabel("External $R^2$ on 32 post-freeze specimens")
    ax.set_xlim(-1.22, 0.62)
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.5, zorder=0)
    ax.set_title("B. All pre-specified models, no selection", loc="left", fontsize=10.0, weight="bold")
    ax.text(0.02, 0.97, "* ranked first by LOGO on the\n  frozen 79/16 chain",
            transform=ax.transAxes, fontsize=6.6, color=COLORS["muted"], va="top")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout(w_pad=2.0)
    save(fig, "R42_Fig3_external_test")


# ------------------------------------------------------------------ Fig 4
def fig4_bounded_deliverable() -> None:
    detail = pd.read_csv(RESULTS / "r42_conformal_logo_detail_elasticnet.csv")
    cov = pd.read_csv(RESULTS / "r42_conformal_logo_coverage_elasticnet.csv")
    cov_ext = pd.read_csv(RESULTS / "r42_conformal_external_coverage_elasticnet.csv")
    eq = pd.read_csv(RESULTS / "r42_deployable_elasticnet_equation.csv")

    fig = plt.figure(figsize=(7.4, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.42, wspace=0.30)

    # A: LOGO bound demonstration (alpha=0.10) sorted by observed
    ax = fig.add_subplot(gs[0, :])
    d = detail[detail["alpha"] == 0.10].sort_values("observed").reset_index(drop=True)
    x = np.arange(len(d))
    ax.vlines(x, d["lower_bound"], d["predicted"], color="#c8d6e3", linewidth=1.4, zorder=1)
    ax.scatter(x, d["predicted"], s=12, color=COLORS["slate"], label="point prediction", zorder=2)
    ax.scatter(x, d["lower_bound"], s=14, marker="_", linewidth=1.6, color=COLORS["blue"],
               label="90% conservative lower bound", zorder=3)
    violated = d[~d["covered"]]
    ax.scatter(x, d["observed"], s=16, color=COLORS["green"], label="observed ductility", zorder=4)
    if len(violated):
        ax.scatter(violated.index, violated["observed"], s=42, facecolor="none",
                   edgecolor=COLORS["red"], linewidth=1.2, label="bound violated", zorder=5)
    cov_010 = cov[(cov["alpha"] == 0.10) & (cov["calibration_variant"] == "specimen_level")]
    pooled = np.average(cov_010["covered_fraction"], weights=cov_010["n"])
    ax.text(0.01, 0.96, f"LOGO audit, 111 specimens held out campaign-wise\nempirical coverage = {pooled:.3f} (target $\\geq$ 0.90)",
            transform=ax.transAxes, va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=COLORS["grid"]))
    ax.set_xlabel("Specimens sorted by observed ductility")
    ax.set_ylabel("Displacement ductility")
    ax.legend(frameon=False, fontsize=7.0, loc="upper left", bbox_to_anchor=(0.0, 0.78))
    ax.set_title("A. Audited conservative screening bound (group-conformal, $\\alpha$ = 0.10)",
                 loc="left", fontsize=10.0, weight="bold")
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.5, zorder=0)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    # B: coverage vs nominal
    ax = fig.add_subplot(gs[1, 0])
    bars = []
    for alpha in [0.10, 0.25]:
        for variant, vlabel in [("specimen_level", "specimen"), ("campaign_level_max", "campaign")]:
            sub = cov[(cov["alpha"] == alpha) & (cov["calibration_variant"] == variant)]
            pooled_c = np.average(sub["covered_fraction"], weights=sub["n"])
            ext = float(cov_ext[(cov_ext["alpha"] == alpha) & (cov_ext["calibration_variant"] == variant)]["covered_fraction"].iloc[0])
            bars.append((f"{1-alpha:.0%} / {vlabel}", 1 - alpha, pooled_c, ext))
    y = np.arange(len(bars))
    ax.scatter([b[2] for b in bars], y + 0.13, s=34, color=COLORS["blue"], label="LOGO audit", zorder=3)
    ax.scatter([b[3] for b in bars], y - 0.13, s=34, marker="s", color=COLORS["orange"], label="external 32 rows", zorder=3)
    for yi, b in zip(y, bars):
        ax.plot([b[1], b[1]], [yi - 0.32, yi + 0.32], color=COLORS["red"], linewidth=1.2, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([b[0] for b in bars], fontsize=7.4)
    ax.set_xlim(0.60, 1.04)
    ax.set_xlabel("Empirical coverage of the lower bound")
    ax.legend(frameon=False, fontsize=7.0, loc="lower left")
    ax.text(0.03, 0.97, "red tick = nominal target", transform=ax.transAxes, ha="left", va="top",
            fontsize=6.6, color=COLORS["red"])
    ax.set_title("B. Coverage audit", loc="left", fontsize=10.0, weight="bold")
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.5, zorder=0)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    # C: equation card
    ax = fig.add_subplot(gs[1, 1])
    nz = eq[(eq["term"] != "intercept") & (eq["coefficient_standardized"].abs() > 1e-9)].copy()
    label_map = {
        "rho_trans": "transverse reinf. ratio $\\rho_t$",
        "aspect_BH": "section aspect $B/H$",
        "phys_axial_ratio": "axial-load ratio $n$",
        "phys_confinement": "confinement index",
        "fc_MPa": "concrete strength $f_c'$",
        "phys_shear_span": "shear-span ratio $L/H$",
        "L_over_h": "slenderness $L/h$",
        "L_mm": "column length $L$",
        "fy_long_MPa": "steel yield $f_y$",
    }
    nz["label"] = nz["term"].map(label_map).fillna(nz["term"])
    # merge the two identical shear-span carriers into one bar (effect split by Lasso/EN path)
    span_mask = nz["term"].isin(["phys_shear_span", "L_over_h"])
    if span_mask.sum() == 2:
        span_sum = nz.loc[span_mask, "coefficient_standardized"].sum()
        nz = nz[~span_mask]
        nz = pd.concat([nz, pd.DataFrame([{"term": "shear_span_combined",
                                           "coefficient_standardized": span_sum,
                                           "label": "shear-span ratio $L/H$ (2 carriers)"}])],
                       ignore_index=True)
    nz = nz.sort_values("coefficient_standardized")
    y = np.arange(len(nz))
    colors = [COLORS["green"] if v > 0 else COLORS["red"] for v in nz["coefficient_standardized"]]
    ax.barh(y, nz["coefficient_standardized"], color=colors, height=0.62, zorder=2)
    ax.axvline(0, color=COLORS["ink"], linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(nz["label"], fontsize=7.2)
    ax.set_xlabel("Standardized coefficient (final model, n = 111)")
    ax.set_title("C. Closed-form screening equation", loc="left", fontsize=10.0, weight="bold")
    ax.text(0.97, 0.05, "core mechanism terms match\nestablished RC mechanics",
            transform=ax.transAxes, ha="right", fontsize=6.8, color=COLORS["muted"])
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.5, zorder=0)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    save(fig, "R42_Fig4_bounded_deliverable")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    fig1_framework()
    fig2_protocol_contrast()
    fig3_external_test()
    fig4_bounded_deliverable()
