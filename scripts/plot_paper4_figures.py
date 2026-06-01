"""
Paper 4 — Figures for manuscript (parity, Delta R2, group sizes, seed sweep, perm. importance).

Requires: results/rc_oof_predictions.csv, results/rc_delta_r2.json,
          results/seed_sweep_random_kfold.csv, results/permutation_importance_groupcv_mean.csv
Output: `results/figures/` — `Fig01_*`…`Fig04_*` (main); `FigS1_*`, `FigS4_*`, `FigS5_*` (supplementary);
300 dpi PNG + vector PDF.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure_style_paper4 import add_panel_letter, apply_sci_figure_style, feature_name_to_label, save_fig_both

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
OOF = RES / "rc_oof_predictions.csv"
LOCK = RES / "rc_delta_r2.json"
SEED_SWEEP = RES / "seed_sweep_random_kfold.csv"
PERM = RES / "permutation_importance_groupcv_mean.csv"


def main():
    apply_sci_figure_style()
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OOF)
    with open(LOCK, encoding="utf-8") as f:
        locked = json.load(f)

    y = df["ductility_estimate"].values
    r = df["oof_random"].values
    g = df["oof_group"].values
    lim = max(1e-6, float(np.nanmax(y)) * 1.05)

    # --- Figure 1: parity random vs group ---
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), layout="constrained")
    metrics = [
        ("Random 5-fold OOF", r, locked["R2_RandomKFold"], locked["RMSE_random"], "a"),
        ("Source-group 5-fold OOF", g, locked["R2_GroupKFold_source"], locked["RMSE_group"], "b"),
    ]
    for ax, (title, pred, r2v, rmsev, letter) in zip(axes.flat, metrics):
        m = np.isfinite(y) & np.isfinite(pred)
        ax.scatter(y[m], pred[m], alpha=0.72, edgecolors="none", s=22, c="#4c72b0", zorder=2)
        ax.plot([0, lim], [0, lim], "k--", lw=0.9, zorder=1)
        ax.set_xlabel(r"Observed ductility $\mu$")
        ax.set_ylabel(r"Predicted ductility $\hat{\mu}$")
        ax.set_title(title, pad=6)
        add_panel_letter(ax, letter)
        ax.text(
            0.98,
            0.04,
            r"$\mathrm{R}^{2} = " + f"{r2v:.3f}" + r"$" + "\n" + r"RMSE $= " + f"{rmsev:.3f}" + r"$",
            transform=ax.transAxes,
            fontsize=7.5,
            ha="right",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="0.97", edgecolor="0.75", linewidth=0.5),
        )
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)

    fig.suptitle(
        r"RC column ductility (PEER SPD): pre-test predictors only",
        fontsize=9.5,
        y=1.02,
    )
    save_fig_both(fig, FIG / "Fig01_parity_OOF")
    plt.close()

    # --- Figure 2: bar R2 ---
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    names = [
        "HistGBDT\n(random)",
        "HistGBDT\n(grouped)",
        "Dummy\n(random)",
        "Dummy\n(grouped)",
    ]
    vals = [
        locked["R2_RandomKFold"],
        locked["R2_GroupKFold_source"],
        locked["R2_DummyMean_RandomKFold"],
        locked["R2_DummyMean_GroupKFold_source"],
    ]
    colors = ["#2c7fb8", "#d95f0e", "#9ecae1", "#fdae6b"]
    x = np.arange(len(names))
    ax.bar(x, vals, color=colors, width=0.72, edgecolor="0.3", linewidth=0.4)
    for xi, vi in zip(x, vals):
        ax.text(
            float(xi),
            float(vi),
            f"{vi:.3f}",
            ha="center",
            va="bottom" if vi >= 0 else "top",
            fontsize=7.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.axhline(0, color="0.45", ls="--", lw=0.8, zorder=0)
    ax.set_ylabel(r"$\mathrm{R}^{2}$ (out-of-fold)")
    ax.set_xlabel("Model and cross-validation protocol")
    d_r2 = float(locked["delta_R2"])
    ax.set_title(
        r"Out-of-fold $\mathrm{R}^{2}$: $\Delta \mathrm{R}^{2}_{\mathrm{rand}-\mathrm{grp}} = "
        + f"{d_r2:.3f}$"
        + "\n"
        + r"(dummy $=$ training-fold mean; same splits and imputation)",
        fontsize=8.5,
        pad=8,
    )
    fig.tight_layout()
    save_fig_both(fig, FIG / "Fig02_R2_baseline_bars")
    plt.close()

    # --- Figure 3: samples per source ---
    vc = df["source_group"].value_counts().sort_values(ascending=True)
    h = max(4.0, min(10.0, 0.22 * len(vc)))
    fig, ax = plt.subplots(figsize=(6.2, h))
    vc.plot(kind="barh", ax=ax, color="#6a51a3", edgecolor="0.25", linewidth=0.4)
    ax.set_xlabel("Number of specimens")
    ax.set_ylabel(r"Campaign label (author + year)")
    ax.set_title(r"Sample size per $\mathrm{source\_group}$ ($n=79$ total)", fontsize=9)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    save_fig_both(fig, FIG / "Fig03_samples_per_source_group")
    plt.close()

    # --- Figure 4: seed sweep histogram ---
    if SEED_SWEEP.is_file():
        ds = pd.read_csv(SEED_SWEEP)
        col = "delta_R2_vs_group5" if "delta_R2_vs_group5" in ds.columns else ds.columns[-1]
        vals = ds[col].dropna().values
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        ax.hist(vals, bins=14, color="#3182bd", edgecolor="white", linewidth=0.4, alpha=0.95)
        m_, s_ = float(np.mean(vals)), float(np.std(vals, ddof=0))
        ax.axvline(m_, color="0.1", ls="--", lw=1.0, label=rf"mean $= {m_:.3f}$", zorder=3)
        if "delta_R2" in locked:
            d0 = float(locked["delta_R2"])
            ax.axvline(
                d0,
                color="#c41e3a",
                ls="-",
                lw=1.1,
                label=r"reference $\Delta \mathrm{R}^{2} = " + f"{d0:.3f}$ (79 rows)",
                zorder=3,
            )
        ax.set_xlabel(
            r"$\Delta \mathrm{R}^{2} = \mathrm{R}^{2}_{\mathrm{random}} - \mathrm{R}^{2}_{\mathrm{group,ref}}$"
            + "\n"
            + r"($\mathrm{R}^{2}_{\mathrm{group,ref}}$ from fixed 5-fold grouped CV; random CV seeds varied)"
        )
        ax.set_ylabel("Count (of 50 seeds)")
        ax.set_title(r"Distribution of $\Delta \mathrm{R}^{2}$ over random 5-fold seeds")
        leg = ax.legend(
            loc="upper left",
            frameon=True,
            fancybox=False,
            edgecolor="0.5",
            fontsize=7.5,
        )
        ax.text(
            0.99,
            0.35,
            rf"over seeds: mean $= {m_:.3f}$, SD $= {s_:.3f}$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.5,
            color="0.2",
        )
        fig.tight_layout()
        save_fig_both(fig, FIG / "Fig04_DeltaR2_random_seed_sweep")
        plt.close()

    # --- Figure 5: permutation importance ---
    if PERM.is_file():
        p = pd.read_csv(PERM)
        std_col = "importance_std_repeats_avg_across_folds" if "importance_std_repeats_avg_across_folds" in p.columns else None
        p = p.sort_values("importance_mean", ascending=False).head(6)
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        y_pos = np.arange(len(p))
        errs = p[std_col].values if std_col else None
        labels = [feature_name_to_label(str(x)) for x in p["feature"].values]
        ax.barh(
            y_pos,
            p["importance_mean"].values,
            xerr=errs,
            color="#31a354",
            ecolor="0.35",
            capsize=2.2,
            linewidth=0.6,
            error_kw={"elinewidth": 0.7, "capthick": 0.7},
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel(
            r"Mean $\Delta \mathrm{R}^{2}$ when feature is permuted (grouped-CV, test folds)"
        )
        ax.set_title(
            "Permutation importance (top six predictors)\n"
            r"Error bars: SD across 15 repeat permutations, averaged over folds (not 95% CI).",
            fontsize=8.5,
            pad=6,
        )
        fig.tight_layout()
        # Permutation importance → supplementary (main text capped at four figures for typical journals)
        save_fig_both(fig, FIG / "FigS4_permutation_importance_Top6")
        plt.close()

    # --- Supplementary: residuals ---
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    cats = df["source_group"].astype("category").cat.codes
    sc = ax.scatter(
        y,
        g - y,
        c=cats,
        cmap="tab20",
        alpha=0.8,
        s=32,
        edgecolors="none",
    )
    ax.axhline(0, color="0.1", lw=0.8)
    ax.set_xlabel(r"Observed $\mu$")
    ax.set_ylabel(r"Residual $\hat{\mu} - \mu$ (grouped OOF)")
    ax.set_title(r"Grouped-OOF residuals (colour: $\mathrm{source\_group}$ index)")
    cbar = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Group index (categorical)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=7)
    fig.tight_layout()
    save_fig_both(fig, FIG / "FigS1_residuals_groupedOOF_by_source")
    plt.close()

    # --- Supplementary: mean ratio by group ---
    try:
        df2 = df.copy()
        m = np.isfinite(df2["ductility_estimate"].values) & np.isfinite(df2["oof_group"].values)
        df2 = df2.loc[m]
        yobs = df2["ductility_estimate"].values
        yhat = df2["oof_group"].values
        df2 = df2.assign(_ratio=np.where(yobs > 0, yhat / yobs, np.nan))
        gmean = (
            df2.groupby("source_group", sort=False)["_ratio"]
            .mean()
            .dropna()
            .sort_values()
        )
        if len(gmean) > 0:
            h2 = max(4.0, min(9.0, 0.2 * len(gmean)))
            fig, ax = plt.subplots(figsize=(6.2, h2))
            gmean.plot(kind="barh", ax=ax, color="#6baed6", edgecolor="0.25", linewidth=0.4)
            ax.axvline(1.0, color="0.2", ls="--", lw=0.9)
            ax.set_xlabel(r"Mean of $\hat{\mu}/\mu$ (grouped OOF, per campaign)")
            ax.set_ylabel(r"Campaign (author + year)")
            ax.set_title(
                r"Exploratory: mean prediction ratio by $\mathrm{source\_group}$",
                fontsize=8.5,
            )
            ax.tick_params(axis="y", labelsize=6.5)
            fig.tight_layout()
            save_fig_both(fig, FIG / "FigS5_group_mean_pred_over_obs")
            plt.close()
    except Exception:
        pass

    print(f"Figures saved to {FIG} (300 dpi PNG + PDF)")


if __name__ == "__main__":
    main()
