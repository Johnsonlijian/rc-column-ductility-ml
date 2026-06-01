"""
R03 campaign-structure audit for the RC-column ductility manuscript.

This script quantifies how much of each target/feature varies between
experimental campaigns. It supports the revised paper claim that pooled
structural-engineering ML data are hierarchical domains, not i.i.d. rows.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_physics_constrained_ml import compute_features


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "rc_ml_dataset.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "upgraded_figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 7.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
    }
)


def icc_one_way(values: pd.Series, groups: pd.Series) -> dict:
    frame = pd.DataFrame({"y": values, "group": groups}).dropna()
    counts = frame.groupby("group")["y"].size()
    keep = counts[counts >= 2].index
    frame = frame[frame["group"].isin(keep)].copy()
    n = len(frame)
    k = frame["group"].nunique()
    if n <= k or k < 2:
        return {"icc1": np.nan, "between_share": np.nan, "within_share": np.nan, "n": n, "groups": k}

    grand = frame["y"].mean()
    grouped = frame.groupby("group")["y"]
    means = grouped.mean()
    ns = grouped.size()
    ss_between = float(((means - grand) ** 2 * ns).sum())
    ss_within = float(grouped.apply(lambda s: ((s - s.mean()) ** 2).sum()).sum())
    df_between = k - 1
    df_within = n - k
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within if df_within else np.nan
    n_bar = (n - (ns.pow(2).sum() / n)) / (k - 1)
    icc = (ms_between - ms_within) / (ms_between + (n_bar - 1) * ms_within)
    total = ss_between + ss_within
    return {
        "icc1": float(icc),
        "between_share": float(ss_between / total) if total > 0 else np.nan,
        "within_share": float(ss_within / total) if total > 0 else np.nan,
        "n": int(n),
        "groups": int(k),
    }


def main() -> None:
    df = pd.read_csv(DATA)
    df = df[df["ductility_estimate"].notna() & (df["ductility_estimate"].astype(float) > 0)].copy()
    valid_groups = df["source_group"].value_counts()
    df = df[df["source_group"].isin(valid_groups[valid_groups >= 2].index)].copy()
    df = compute_features(df)

    variables = [
        ("ductility_estimate", "Ductility target"),
        ("fc_MPa", "Concrete strength"),
        ("fy_long_MPa", "Long. steel yield"),
        ("rho_long", "Long. reinforcement"),
        ("rho_trans", "Trans. reinforcement"),
        ("phys_axial_ratio", "Axial-load ratio"),
        ("phys_shear_span", "Shear-span ratio"),
        ("phys_confinement", "Confinement index"),
        ("phys_n_conf", "Axial x confinement"),
        ("phys_flexure", "Flexure index"),
    ]

    rows = []
    for col, label in variables:
        out = icc_one_way(df[col].astype(float), df["source_group"])
        rows.append({"variable": col, "label": label, **out})
    audit = pd.DataFrame(rows).sort_values("icc1", ascending=False)
    audit.to_csv(RESULTS / "r03_feature_campaign_icc.csv", index=False)

    campaign = (
        df.groupby("source_group")
        .agg(
            n=("ductility_estimate", "size"),
            mu_mean=("ductility_estimate", "mean"),
            mu_min=("ductility_estimate", "min"),
            mu_max=("ductility_estimate", "max"),
            axial_mean=("phys_axial_ratio", "mean"),
            confinement_mean=("phys_confinement", "mean"),
            shear_span_mean=("phys_shear_span", "mean"),
        )
        .reset_index()
        .sort_values(["mu_mean", "n"], ascending=[False, False])
    )
    campaign.to_csv(RESULTS / "r03_campaign_summary.csv", index=False)

    fig = plt.figure(figsize=(7.2, 5.2), constrained_layout=False)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.4, 1.0], height_ratios=[1.0, 0.9], hspace=0.42, wspace=0.36)

    ax0 = fig.add_subplot(gs[0, 0])
    order = campaign["source_group"].tolist()
    y_pos = np.arange(len(order))
    ax0.hlines(y_pos, campaign["mu_min"], campaign["mu_max"], color="#9aa3ad", lw=1.0, alpha=0.9)
    sizes = 18 + 5 * campaign["n"].to_numpy()
    ax0.scatter(campaign["mu_mean"], y_pos, s=sizes, color="#1f77b4", edgecolor="white", lw=0.5, zorder=3)
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(order, fontsize=5.5)
    ax0.invert_yaxis()
    ax0.set_xlabel("Observed displacement ductility, campaign mean and range")
    ax0.set_title("a  Campaigns form distinct source domains", loc="left", fontweight="bold")
    ax0.grid(axis="x", color="#d9dde3", lw=0.5, alpha=0.8)

    ax1 = fig.add_subplot(gs[0, 1])
    vals = audit["icc1"].to_numpy()
    labels = audit["label"].tolist()
    yp = np.arange(len(audit))
    colors = np.where(audit["variable"].eq("ductility_estimate"), "#c43b3b", "#3c6e91")
    ax1.hlines(yp, 0, vals, color="#c6ccd3", lw=1.0)
    ax1.scatter(vals, yp, s=38, color=colors, edgecolor="white", lw=0.5, zorder=3)
    ax1.axvline(0.5, color="#c43b3b", ls="--", lw=0.8)
    ax1.set_yticks(yp)
    ax1.set_yticklabels(labels, fontsize=6.3)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.05, max(0.85, float(np.nanmax(vals)) + 0.05))
    ax1.set_xlabel("ICC(1), one-way campaign effect")
    ax1.set_title("b  Feature hierarchy is not only a target issue", loc="left", fontweight="bold")
    ax1.grid(axis="x", color="#d9dde3", lw=0.5, alpha=0.8)

    ax2 = fig.add_subplot(gs[1, 0])
    mat_cols = ["axial_mean", "confinement_mean", "shear_span_mean"]
    mat = campaign[mat_cols].to_numpy(dtype=float)
    mat = (mat - np.nanmin(mat, axis=0)) / np.maximum(np.nanmax(mat, axis=0) - np.nanmin(mat, axis=0), 1e-12)
    im = ax2.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(order, fontsize=5.5)
    ax2.set_xticks(np.arange(len(mat_cols)))
    ax2.set_xticklabels(["Axial load", "Confinement", "Shear span"], rotation=20, ha="right")
    ax2.set_title("c  Campaigns occupy different mechanical regimes", loc="left", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.035, pad=0.02)
    cbar.set_label("Within-column normalized mean")

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis("off")
    note = (
        "Interpretation\n"
        "ICC(1)=0.501 for ductility means roughly half\n"
        "of target variance is between campaigns. Several\n"
        "mechanistic predictors also vary by campaign, so a\n"
        "random split can test within-source interpolation\n"
        "rather than unseen-source transfer.\n\n"
        "Use in manuscript\n"
        "This supports a source-aware validation standard;\n"
        "it does not prove a deployable ductility predictor."
    )
    ax3.text(
        0.02,
        0.98,
        note,
        va="top",
        ha="left",
        fontsize=7.4,
        linespacing=1.25,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f4f6f8", edgecolor="#d1d7de", lw=0.7),
    )

    fig.suptitle("Campaign structure explains why source-aware validation is required", y=0.985, fontsize=10.5, fontweight="bold")
    for ext in ["png", "pdf"]:
        fig.savefig(FIGURES / f"R03_campaign_structure_audit.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
