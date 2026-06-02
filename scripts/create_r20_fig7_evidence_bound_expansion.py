"""Create the cleaned Fig. 7 evidence-bound expansion figure.

The figure uses only derived project result tables:
- R23 target-repair audit
- R28 hierarchical source-effect models
- R26 source-design experiment
- R29 boundary-probe predictions

It replaces the internal R17 "hard increment" wording with submission-facing
panel titles and exports PNG/PDF/SVG copies.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_DIR / "results"
FIG_DIR = PROJECT_DIR / ("figures" if (PROJECT_DIR / "figures").exists() else "upgraded_figures")


PALETTE = {
    "ink": "#1f2937",
    "muted": "#6b7280",
    "grid": "#e5e7eb",
    "blue": "#2f6f9f",
    "teal": "#2a9d8f",
    "green": "#4c956c",
    "gold": "#d99a2b",
    "red": "#c44536",
    "slate": "#64748b",
    "light_red": "#f7e9e7",
    "light_blue": "#e8f2f7",
    "light_gray": "#f3f4f6",
}


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8.5,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.9,
            "axes.edgecolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "figure.dpi": 180,
            "savefig.dpi": 300,
        }
    )


def panel_label(ax: plt.Axes, label: str, title: str) -> None:
    ax.text(
        0.0,
        1.08,
        f"{label}  {title}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        color=PALETTE["ink"],
    )


def plot_target_repair(ax: plt.Axes) -> None:
    summary = pd.read_csv(RESULTS / "r23_target_repair_summary.csv")
    n_rule_change = int(summary["n"].sum())
    n_admitted = int(summary.get("admissible_now", pd.Series([0])).sum())

    labels = ["Same target rule", "Rule change required"]
    values = [n_admitted, n_rule_change]
    colors = [PALETTE["blue"], PALETTE["gold"]]
    y = np.arange(len(labels))
    ax.barh(y, values, color=colors, edgecolor="white", height=0.56)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Target-repair candidates")
    ax.set_xlim(0, max(values) * 1.18 if max(values) else 1)
    ax.grid(axis="x", color=PALETTE["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for yi, value in zip(y, values):
        ax.text(value + 0.5, yi, str(value), va="center", ha="left", fontsize=9, color=PALETTE["ink"])
    ax.text(
        0.02,
        0.94,
        "No candidate is admitted\nunder the existing positive-backbone rule.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=PALETTE["muted"],
        fontsize=8,
    )
    panel_label(ax, "A", "Target repair is a rule-boundary audit")


def plot_hierarchy(ax: plt.Axes) -> None:
    models = pd.read_csv(RESULTS / "r28_hierarchical_source_effect_models.csv")
    keep = [
        "M0_null_random_source",
        "M1_mechanical_core_random_source",
        "M2_mechanical_plus_failure_code",
        "M3_mechanical_plus_damage_flag",
        "M4_mechanical_plus_observability_score",
    ]
    labels = ["Null", "Mech.", "+ failure", "+ damage", "+ observ."]
    models = models.set_index("model").loc[keep].reset_index()
    fixed = models["marginal_R2_fixed_only"].clip(lower=0).to_numpy()
    source = models["source_share_of_total_variance"].clip(lower=0).to_numpy()
    residual = np.maximum(0, 1 - fixed - source)
    x = np.arange(len(labels))
    ax.bar(x, fixed, color=PALETTE["blue"], label="Fixed effects")
    ax.bar(x, source, bottom=fixed, color=PALETTE["gold"], label="Source effect")
    ax.bar(x, residual, bottom=fixed + source, color=PALETTE["light_gray"], edgecolor="#d1d5db", label="Residual")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Variance share")
    ax.set_xticks(x, labels, rotation=32, ha="right")
    ax.grid(axis="y", color=PALETTE["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.52, 1.28), ncol=3, fontsize=8, handlelength=1.4, columnspacing=0.9)
    panel_label(ax, "B", "Source effects remain after mechanics")


def plot_source_design(ax: plt.Axes) -> None:
    summary = pd.read_csv(RESULTS / "r26_joint_coverage_observability_source_selection_summary.csv")
    df = summary[summary["weighting"].eq("campaign_balanced")].copy()
    wanted = {
        "random": ("Random", PALETTE["slate"], "o"),
        "maxmin_mechanical_coverage": ("Mechanical coverage", PALETTE["blue"], "o"),
        "joint_coverage_observability_lambda_0.50": ("Joint coverage-observability", PALETTE["green"], "o"),
        "observability_first": ("Observability first", PALETTE["red"], "s"),
    }
    for key, (label, color, marker) in wanted.items():
        sub = df[df["strategy"].eq(key)].sort_values("k")
        if sub.empty:
            continue
        ax.plot(
            sub["k"],
            sub["median_MAE"],
            color=color,
            marker=marker,
            lw=2.0,
            ms=4.5,
            label=label,
        )
        if key != "observability_first" and {"q05_MAE", "q95_MAE"}.issubset(sub.columns):
            ax.fill_between(
                sub["k"].to_numpy(),
                sub["q05_MAE"].to_numpy(),
                sub["q95_MAE"].to_numpy(),
                color=color,
                alpha=0.10,
                lw=0,
            )
    ax.set_xlabel("Selected source domains")
    ax.set_ylabel("Median MAE on unselected sources")
    ax.set_xticks(sorted(df["k"].unique()))
    ax.grid(color=PALETTE["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=7.5)
    panel_label(ax, "C", "Source design affects MAE\nbut does not solve transfer")


def plot_boundary_probes(ax: plt.Axes) -> None:
    pred = pd.read_csv(RESULTS / "r29_boundary_external_like_probe_predictions.csv")
    pred = pred[pred["weighting"].eq("campaign_balanced")].copy()
    x = pred["ductility_estimate"].to_numpy(dtype=float)
    y = pred["prediction"].to_numpy(dtype=float)
    limit = max(float(np.nanmax(x)), float(np.nanmax(y))) + 0.7
    lower = -0.25
    grid = np.linspace(lower, limit, 200)
    ax.fill_between(grid, grid, limit, color=PALETTE["light_red"], alpha=0.8, label="Predicted > observed")
    ax.plot([lower, limit], [lower, limit], ls="--", lw=1.2, color="#cbd5e1")
    color_map = {"flexure": PALETTE["blue"], "shear": PALETTE["red"], "flexure-shear": PALETTE["green"]}
    for mode, g in pred.groupby("official_failure_mode"):
        ax.scatter(
            g["ductility_estimate"],
            g["prediction"],
            s=52,
            color=color_map.get(str(mode), PALETTE["muted"]),
            edgecolor="white",
            lw=0.8,
            label=str(mode),
            zorder=3,
        )
    for _, row in pred.iterrows():
        name = str(row["source_group"]).replace("_", " ")
        ax.text(row["ductility_estimate"] + 0.08, row["prediction"] + 0.04, name, fontsize=7.2, color=PALETTE["muted"])
    ax.set_xlim(lower, limit)
    ax.set_ylim(lower, limit)
    ax.set_xlabel("Observed ductility")
    ax.set_ylabel("Predicted ductility")
    ax.grid(color=PALETTE["grid"], lw=0.8)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="lower right", fontsize=7.3)
    ax.text(
        0.97,
        0.93,
        "Boundary rows: n = 4 sources,\nnot pooled for LOGO statistics",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color=PALETTE["muted"],
    )
    panel_label(ax, "D", "Boundary rows are probes,\nnot validation folds")


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 6.45), constrained_layout=False)
    plot_target_repair(axes[0, 0])
    plot_hierarchy(axes[0, 1])
    plot_source_design(axes[1, 0])
    plot_boundary_probes(axes[1, 1])
    fig.subplots_adjust(left=0.075, right=0.985, top=0.92, bottom=0.10, wspace=0.40, hspace=0.64)
    fig.text(
        0.08,
        0.025,
        "All panels use derived PEER-based project results. Post-test mechanism labels and boundary rows are diagnostic; they are not deployable inputs.",
        ha="left",
        va="bottom",
        fontsize=7.4,
        color=PALETTE["muted"],
    )
    out_base = FIG_DIR / "Fig7_Evidence_Bound_Expansion_redesign"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_base.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_base.with_suffix('.png')}")


if __name__ == "__main__":
    main()
