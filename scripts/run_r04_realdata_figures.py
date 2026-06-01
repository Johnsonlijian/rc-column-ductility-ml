"""R04 real-data replacement figures and figure-provenance roster.

This script replaces earlier mock/synthetic explanatory plots with figures
driven by analysis outputs generated from the project dataset. Conceptual
schematics are not redrawn here; instead, the generated R04 audit labels them
explicitly as conceptual and not evidence-bearing.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "upgraded_figures" if (ROOT / "upgraded_figures").exists() else ROOT / "figures"
ROUND_DIR = ROOT / "rounds" / "R04_references_formula_figures_2026-06-01"
FIGURES.mkdir(exist_ok=True)
ROUND_DIR.mkdir(parents=True, exist_ok=True)


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 7.2,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
    }
)

BLUE = "#3768a6"
TEAL = "#2a9d8f"
AMBER = "#e09f3e"
RED = "#c44536"
GRAY = "#5f6c7b"
LIGHT = "#edf1f5"
DARK = "#17212b"


def save(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{stem}.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def top_grouped_model(perf: pd.DataFrame) -> str:
    grouped = perf[(perf["protocol"] == "grouped") & (~perf["model"].str.contains("Dummy", case=False))]
    return grouped.sort_values("R2", ascending=False).iloc[0]["model"]


def make_feature_transfer_figure() -> None:
    stability = pd.read_csv(RESULTS / "r02_lasso_feature_stability.csv")
    icc = pd.read_csv(RESULTS / "r03_feature_campaign_icc.csv")
    perf = pd.read_csv(RESULTS / "r02_method_hardening_performance.csv")

    stability = stability.sort_values("selection_frequency", ascending=True)
    icc_top = icc.sort_values("icc1", ascending=True).tail(9)
    model_order = [
        "Dummy mean",
        "Ridge alpha10 + all",
        "Lasso alpha1 + all",
        "ElasticNetCV + physics",
        "DecisionTree-3 + all",
        "HistGBDT base",
        "HistGBDT +physics L2=10",
    ]
    protocols = ["random", "grouped", "logo"]
    heat = (
        perf[perf["model"].isin(model_order)]
        .pivot(index="model", columns="protocol", values="R2")
        .reindex(index=model_order, columns=protocols)
    )
    top_model = top_grouped_model(perf)
    top_r2 = perf[(perf["model"] == top_model) & (perf["protocol"] == "grouped")]["R2"].iloc[0]
    target_icc = icc.loc[icc["variable"] == "ductility_estimate", "icc1"].iloc[0]

    fig = plt.figure(figsize=(7.35, 6.1))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 0.88], height_ratios=[1.0, 0.85], hspace=0.43, wspace=0.42)

    ax0 = fig.add_subplot(gs[0, 0])
    y = np.arange(len(stability))
    colors = np.where(stability["coef_mean"] >= 0, TEAL, RED)
    ax0.hlines(y, stability["coef_ci_lo"], stability["coef_ci_hi"], color="#aeb8c2", lw=1.4, zorder=1)
    ax0.scatter(
        stability["coef_mean"],
        y,
        s=70 + stability["selection_frequency"] * 210,
        color=colors,
        edgecolor="white",
        lw=0.5,
        zorder=2,
    )
    ax0.axvline(0, color=DARK, lw=0.8)
    ax0.set_yticks(y)
    ax0.set_yticklabels(stability["feature"].str.replace("phys_", "", regex=False), fontsize=6.5)
    ax0.set_xlabel("Bootstrap coefficient, LASSO alpha=1")
    ax0.set_title("a  Real fold-level sparse-feature stability", loc="left", fontweight="bold")
    ax0.grid(axis="x", color="#d9dde3", lw=0.45)
    ax0.text(
        0.02,
        -0.18,
        "Dot size = feature-selection frequency; line = empirical bootstrap interval.",
        transform=ax0.transAxes,
        fontsize=6.3,
        color=GRAY,
    )

    ax1 = fig.add_subplot(gs[0, 1])
    y2 = np.arange(len(icc_top))
    ax1.barh(y2, icc_top["icc1"], color=[AMBER if v == "ductility_estimate" else BLUE for v in icc_top["variable"]], height=0.62)
    ax1.axvline(0.5, color=RED, lw=0.9, ls="--")
    ax1.set_yticks(y2)
    ax1.set_yticklabels(icc_top["label"], fontsize=6.2)
    ax1.set_xlim(0, 1.02)
    ax1.set_xlabel("ICC(1): between-campaign share")
    ax1.set_title("b  The target and predictors are campaign-structured", loc="left", fontweight="bold")
    ax1.grid(axis="x", color="#d9dde3", lw=0.45)

    ax2 = fig.add_subplot(gs[1, 0])
    im = ax2.imshow(heat.to_numpy(dtype=float), cmap="RdBu_r", vmin=-0.35, vmax=0.35, aspect="auto")
    ax2.set_xticks(np.arange(len(protocols)))
    ax2.set_xticklabels(["Random", "Grouped", "LOGO"])
    ax2.set_yticks(np.arange(len(model_order)))
    ax2.set_yticklabels(model_order, fontsize=6.1)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            val = heat.iloc[i, j]
            ax2.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=6.0, color=DARK)
    ax2.set_title("c  Capacity control matters more than one algorithm label", loc="left", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.02)
    cbar.set_label("OOF R2", fontsize=6.2)
    cbar.ax.tick_params(labelsize=6)

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis("off")
    box = (
        "Evidence boundary\n\n"
        f"Target ICC(1): {target_icc:.3f}\n"
        f"Best grouped point estimate: {top_model}\n"
        f"Grouped R2: {top_r2:+.3f}\n\n"
        "Interpretation:\n"
        "the signal is real-data and model-relative;\n"
        "it is not a deployment-grade predictor."
    )
    ax3.text(
        0,
        1,
        box,
        va="top",
        ha="left",
        fontsize=8.0,
        linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.55", facecolor=LIGHT, edgecolor="#c7d0d9", lw=0.8),
    )
    fig.suptitle("Source-aware ductility prediction: real-data evidence for restrained models", fontsize=10.5, fontweight="bold", y=0.993)
    save(fig, "R04_feature_transfer_realdata")


def make_group_error_figure() -> None:
    perf = pd.read_csv(RESULTS / "r02_method_hardening_performance.csv")
    oof = pd.read_csv(RESULTS / "r02_method_hardening_grouped_oof_predictions.csv")
    model = top_grouped_model(perf)
    y = oof["ductility_estimate"].to_numpy(dtype=float)
    pred = oof[model].to_numpy(dtype=float)
    residual = pred - y
    oof = oof.assign(pred=pred, residual=residual, abs_error=np.abs(residual))
    group = (
        oof.groupby("source_group")
        .agg(n=("filename", "size"), mean_obs=("ductility_estimate", "mean"), bias=("residual", "mean"), mae=("abs_error", "mean"))
        .reset_index()
        .sort_values("mae", ascending=False)
    )

    fig = plt.figure(figsize=(7.35, 5.45))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.0], height_ratios=[1.0, 0.86], hspace=0.42, wspace=0.34)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.scatter(y, pred, s=24, c=np.clip(np.abs(residual), 0, 7), cmap="magma_r", edgecolor="white", lw=0.35)
    lo = max(0, min(y.min(), pred.min()) * 0.9)
    hi = max(y.max(), pred.max()) * 1.08
    ax0.plot([lo, hi], [lo, hi], color=DARK, lw=0.8, ls="--")
    ax0.set_xlim(lo, hi)
    ax0.set_ylim(lo, hi)
    ax0.set_xlabel("Observed ductility")
    ax0.set_ylabel(f"Grouped OOF prediction\n{model}")
    ax0.set_title("a  Real grouped out-of-fold predictions", loc="left", fontweight="bold")
    ax0.grid(color="#d9dde3", lw=0.45)

    ax1 = fig.add_subplot(gs[0, 1])
    sizes = 50 + group["n"] * 18
    colors = np.where(group["bias"] >= 0, TEAL, RED)
    ax1.scatter(group["mean_obs"], group["bias"], s=sizes, color=colors, alpha=0.75, edgecolor="white", lw=0.6)
    ax1.axhline(0, color=DARK, lw=0.8)
    for k, (_, row) in enumerate(group.head(6).iterrows()):
        dx = -24 if k % 2 == 0 else 24
        dy = -18 if row["bias"] > 0 else 18
        ax1.annotate(
            row["source_group"],
            xy=(row["mean_obs"], row["bias"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=5.6,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#d1d7de", lw=0.4, alpha=0.82),
            arrowprops=dict(arrowstyle="-", color="#8c98a5", lw=0.45, shrinkA=0, shrinkB=2),
        )
    ax1.set_xlabel("Group mean observed ductility")
    ax1.set_ylabel("Group mean prediction error")
    ax1.set_title("b  Error concentrates by campaign", loc="left", fontweight="bold")
    ax1.set_ylim(group["bias"].min() - 0.65, group["bias"].max() + 0.75)
    ax1.grid(color="#d9dde3", lw=0.45)

    ax2 = fig.add_subplot(gs[1, :])
    ordered = group["source_group"].tolist()
    for i, g in enumerate(ordered):
        vals = oof.loc[oof["source_group"] == g, "residual"].to_numpy()
        vals = np.sort(vals)
        offsets = np.linspace(-0.22, 0.22, len(vals)) if len(vals) > 1 else np.array([0.0])
        ax2.scatter(np.full(len(vals), i) + offsets, vals, s=15, color=BLUE, alpha=0.75, edgecolor="white", lw=0.25)
    ax2.axhline(0, color=DARK, lw=0.8)
    ax2.set_xticks(np.arange(len(ordered)))
    ax2.set_xticklabels(ordered, rotation=45, ha="right", fontsize=5.7)
    ax2.set_ylabel("Prediction - observation")
    ax2.set_title("c  Every point is a real specimen; no random jitter or synthetic campaign values", loc="left", fontweight="bold")
    ax2.grid(axis="y", color="#d9dde3", lw=0.45)

    fig.suptitle("Grouped-CV residuals reveal where source-aware transfer breaks", fontsize=10.5, fontweight="bold", y=0.993)
    save(fig, "R04_group_error_realdata")

    group.to_csv(RESULTS / "r04_group_error_summary.csv", index=False)
    group.to_csv(ROUND_DIR / "group_error_summary.csv", index=False)


def make_synthesis_figure() -> None:
    perf = pd.read_csv(RESULTS / "r02_method_hardening_performance.csv")
    boot = pd.read_csv(RESULTS / "r02_group_bootstrap_r2_ci.csv")
    formula = pd.read_csv(RESULTS / "r03_empirical_formula_stress_test_metrics.csv")
    domain = pd.read_csv(RESULTS / "r04_formula_domain_audit.csv")

    lasso_r2 = perf[(perf["model"] == "Lasso alpha1 + all") & (perf["protocol"] == "grouped")]["R2"].iloc[0]
    hist_r2 = perf[(perf["model"] == "HistGBDT base") & (perf["protocol"] == "grouped")]["R2"].iloc[0]
    delta = lasso_r2 - hist_r2
    best_formula = formula.sort_values("r2", ascending=False).iloc[0]
    evaluable = domain["current_table_evaluability"].value_counts().to_dict()
    domain_note = (
        f"{evaluable.get('NOT_EVALUABLE_NUMERIC_DOMAIN_NOT_EXTRACTED', 0)} domains need full-text numeric ranges; "
        f"{evaluable.get('PARTIALLY_EVALUABLE_AVAILABLE_VARIABLES_ONLY', 0)} is partially screenable; "
        f"{evaluable.get('NOT_EVALUABLE_SOURCE_NOT_PINNED', 0)} proxy still needs an exact source clause."
    )

    fig = plt.figure(figsize=(7.35, 4.7))
    ax = fig.add_subplot(111)
    ax.axis("off")

    cards = [
        ("Object", "79 RC-column specimens\n16 campaigns", BLUE),
        ("Mechanism", "confinement, axial load\nand shear-span coupling", TEAL),
        ("Validation", f"grouped CV transfer test\nLASSO-all R2 = {lasso_r2:+.3f}", AMBER),
        ("Comparison", f"formula surrogates:\nstress-test only\nbest R2 = {best_formula['r2']:+.2f}", RED),
        ("Boundary", "no universal predictor;\ndomain filtering required", GRAY),
    ]
    xs = np.linspace(0.105, 0.895, len(cards))
    box_w = 0.155
    box_h = 0.36
    for i, ((title, body, color), x) in enumerate(zip(cards, xs)):
        patch = FancyBboxPatch(
            (x - box_w / 2, 0.49),
            box_w,
            box_h,
            boxstyle="round,pad=0.018,rounding_size=0.018",
            facecolor=color,
            edgecolor="white",
            lw=1.0,
            alpha=0.96,
        )
        ax.add_patch(patch)
        ax.text(x, 0.78, title, color="white", ha="center", va="center", fontsize=8.2, fontweight="bold", zorder=4)
        ax.text(x, 0.67, body, color="white", ha="center", va="center", fontsize=6.35, linespacing=1.18, zorder=4)
        if i < len(cards) - 1:
            ax.annotate(
                "",
                xy=(xs[i + 1] - box_w / 2 - 0.012, 0.67),
                xytext=(x + box_w / 2 + 0.012, 0.67),
                arrowprops=dict(arrowstyle="->", lw=1.0, color="#8793a1"),
            )

    ax.text(
        0.02,
        0.25,
        "Real-data synthesis",
        ha="left",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color=DARK,
    )
    ax.text(
        0.02,
        0.16,
        (
            f"Grouped Delta R2(LASSO-all minus HistGBDT-base) = {delta:+.3f}.\n"
            f"Formula-domain audit: {domain_note}\n"
            "Bootstrap uncertainty and calibration-domain gates prevent stronger deployment claims."
        ),
        ha="left",
        va="center",
        fontsize=7.0,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=LIGHT, edgecolor="#c7d0d9", lw=0.75),
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.suptitle("A bounded source-aware framework for RC-column ductility prediction", fontsize=10.5, fontweight="bold", y=0.98)
    save(fig, "R04_source_aware_synthesis_realdata")


def write_provenance_audit() -> None:
    rows = [
        ("Fig1_source_aware_validation_mechanism", "conceptual schematic + headline real numbers", "Keep only as conceptual overview; caption must say schematic."),
        ("Fig2_PRISMA_data_flow", "count schematic", "Keep only after count verification; not a result figure."),
        ("Fig3_physics_ML_framework", "conceptual workflow", "Keep as methods schematic only."),
        ("Fig4_SHAP_redesign", "mock/synthetic SHAP-like values", "Replace with R04_feature_transfer_realdata."),
        ("Fig5_CV_redesign", "metric visualization; requires R02 metric check", "Keep only if regenerated/checked against r02_method_hardening_performance.csv."),
        ("Fig6_Empirical_redesign", "synthetic true/predicted values", "Replace with R03_empirical_formula_stress_test_realdata plus R04 domain audit."),
        ("Fig7_Physics_redesign", "generated illustrative LASSO paths", "Replace with R04_feature_transfer_realdata."),
        ("Fig8_Gap_redesign", "constructed/random campaign values", "Replace with R04_group_error_realdata."),
        ("Fig9_Selection_redesign", "conceptual decision framework", "Keep only as conceptual schematic if caption states no evidence role."),
        ("Fig10_Summary_redesign", "illustrative random-fold assignment", "Replace with R04_source_aware_synthesis_realdata or label as graphical abstract only."),
        ("R04_feature_transfer_realdata", "real R02/R03 result CSVs", "Submission candidate: evidence figure."),
        ("R04_group_error_realdata", "real grouped OOF specimen predictions", "Submission candidate: evidence figure."),
        ("R04_source_aware_synthesis_realdata", "real metrics + explicit boundary labels", "Submission candidate as synthesis figure; not primary quantitative evidence."),
    ]
    lines = [
        "# R04 Figure Provenance Audit",
        "",
        "Date: 2026-06-01",
        "",
        "## Decision",
        "",
        "All earlier mock/synthetic figures are removed from the evidence storyline. They are either replaced by real-data figures generated in R04 or explicitly downgraded to conceptual schematics.",
        "",
        "| Figure | Source-data status | R04 action |",
        "|---|---|---|",
    ]
    for fig, status, action in rows:
        lines.append(f"| `{fig}` | {status} | {action} |")
    lines += [
        "",
        "## R04 Replacement Figure Contracts",
        "",
        "| New figure | Claim defended | Source data | Evidence role |",
        "|---|---|---|---|",
        "| `R04_feature_transfer_realdata.*` | Source-aware transfer is dominated by campaign hierarchy and restrained model capacity | `r02_lasso_feature_stability.csv`, `r03_feature_campaign_icc.csv`, `r02_method_hardening_performance.csv` | Primary evidence |",
        "| `R04_group_error_realdata.*` | Grouped-CV errors are campaign-specific rather than randomly distributed | `r02_method_hardening_grouped_oof_predictions.csv` | Primary evidence |",
        "| `R04_source_aware_synthesis_realdata.*` | The paper's final claim is a bounded reporting framework, not universal prediction | R02/R03/R04 metric tables | Synthesis/graphical abstract |",
        "",
        "## Submission Rule",
        "",
        "No figure with synthetic/random values may be used as evidence. Conceptual figures must include the word `schematic` or `conceptual` in the caption and must not display fabricated data values.",
    ]
    text = "\n".join(lines)
    (ROOT / "FIGURE_PROVENANCE_AUDIT_R04.md").write_text(text, encoding="utf-8")
    (ROUND_DIR / "figure_provenance_audit.md").write_text(text, encoding="utf-8")


def main() -> None:
    make_feature_transfer_figure()
    make_group_error_figure()
    make_synthesis_figure()
    write_provenance_audit()
    print("R04 real-data replacement figures complete")


if __name__ == "__main__":
    main()
