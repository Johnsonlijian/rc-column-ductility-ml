"""
R05 source-domain transfer analysis for the RC column ductility manuscript.

This script treats experimental campaigns as mechanical source domains and
generates real-data tables and figures for the manuscript upgrade. It uses the
model-ready derived dataset only; no mock or synthetic data are introduced.
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Callable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "processed" / "rc_ml_dataset.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "upgraded_figures"
RANDOM_STATE = 42
SOURCE_COUNT_REPS = 100
BOOTSTRAP_REPS = 5000

BASE_COLS = [
    "B_mm",
    "H_mm",
    "L_mm",
    "D_eq_mm",
    "fc_MPa",
    "fy_long_MPa",
    "rho_long",
    "rho_trans",
    "axial_load_kN",
    "P_over_D",
    "L_over_h",
    "aspect_BH",
]

PHYS_COLS = [
    "phys_axial_ratio",
    "phys_shear_span",
    "phys_confinement",
    "phys_omega_l",
    "phys_shear_demand",
    "phys_size_factor",
    "phys_n_conf",
    "phys_flexure",
]

MECHANIC_COLS = [
    "phys_shear_span",
    "phys_axial_ratio",
    "phys_confinement",
    "rho_long",
    "rho_trans",
    "fc_MPa",
    "fy_long_MPa",
]

LABELS = {
    "ductility_estimate": "Ductility",
    "phys_shear_span": "Shear-span",
    "phys_axial_ratio": "Axial ratio",
    "phys_confinement": "Confinement",
    "phys_omega_l": "Mech. long. ratio",
    "phys_shear_demand": "Shear-demand proxy",
    "phys_size_factor": "Size factor",
    "phys_n_conf": "Axial x confinement",
    "phys_flexure": "Flexure index",
    "rho_long": "Long. reinforcement",
    "rho_trans": "Trans. reinforcement",
    "fc_MPa": "Concrete strength",
    "fy_long_MPa": "Steel yield",
}


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.3,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def compute_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    b = df["B_mm"].astype(float).to_numpy()
    h = df["H_mm"].astype(float).to_numpy()
    length = df["L_mm"].astype(float).to_numpy()
    fc = np.maximum(df["fc_MPa"].astype(float).to_numpy(), 5.0)
    fy = df["fy_long_MPa"].astype(float).to_numpy()
    rho_l = df["rho_long"].astype(float).to_numpy()
    rho_t = df["rho_trans"].astype(float).to_numpy()
    p_kN = df["axial_load_kN"].astype(float).to_numpy()
    d_eq = df["D_eq_mm"].astype(float).to_numpy()

    ag = np.maximum(b * h, 1.0)
    axial_ratio = np.clip(p_kN * 1000.0 / (ag * fc), 0.0, 1.5)
    rho_t_safe = np.maximum(rho_t, 0.0001)
    conf = rho_t_safe * 400.0 / fc

    df["phys_axial_ratio"] = axial_ratio
    df["phys_shear_span"] = length / np.maximum(h, 50.0)
    df["phys_confinement"] = conf
    df["phys_omega_l"] = rho_l * fy / fc
    df["phys_shear_demand"] = (length / np.maximum(d_eq, 50.0)) * np.maximum(axial_ratio, 0.01)
    df["phys_size_factor"] = 1.0 / np.sqrt(1.0 + d_eq / 300.0)
    df["phys_n_conf"] = axial_ratio * conf
    df["phys_flexure"] = df["phys_omega_l"] / np.maximum(axial_ratio + 0.05, 0.1)
    return df


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV)
    df = df[df["ductility_estimate"].notna() & (df["ductility_estimate"].astype(float) > 0)].copy()
    counts = df["source_group"].value_counts()
    valid_groups = counts[counts >= 2].index
    df = df[df["source_group"].isin(valid_groups)].copy().reset_index(drop=True)
    return compute_physics_features(df)


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.nanstd(y_true) < 1e-12:
        return float("nan")
    return float(r2_score(y_true, y_pred))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "R2": safe_r2(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "bias": float(np.mean(y_pred - y_true)),
    }


def linear_pipeline(estimator) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def tree_pipeline(estimator) -> Pipeline:
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])


def make_models() -> dict[str, tuple[list[str], Callable[[], object]]]:
    return {
        "Dummy mean": (BASE_COLS, lambda: Pipeline([("model", DummyRegressor(strategy="mean"))])),
        "Ridge alpha10 + all": (
            BASE_COLS + PHYS_COLS,
            lambda: linear_pipeline(Ridge(alpha=10.0)),
        ),
        "Lasso alpha1 + all": (
            BASE_COLS + PHYS_COLS,
            lambda: linear_pipeline(Lasso(alpha=1.0, max_iter=100000, random_state=RANDOM_STATE)),
        ),
        "ElasticNet alpha1 + physics": (
            PHYS_COLS,
            lambda: linear_pipeline(
                ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=100000, random_state=RANDOM_STATE)
            ),
        ),
        "DecisionTree-3 + all": (
            BASE_COLS + PHYS_COLS,
            lambda: tree_pipeline(DecisionTreeRegressor(max_depth=3, min_samples_leaf=5, random_state=RANDOM_STATE)),
        ),
        "HistGBDT base": (
            BASE_COLS,
            lambda: tree_pipeline(
                HistGradientBoostingRegressor(
                    max_depth=6,
                    learning_rate=0.05,
                    max_iter=400,
                    l2_regularization=1.0,
                    random_state=RANDOM_STATE,
                )
            ),
        ),
        "HistGBDT +physics L2=10": (
            BASE_COLS + PHYS_COLS,
            lambda: tree_pipeline(
                HistGradientBoostingRegressor(
                    max_depth=3,
                    learning_rate=0.03,
                    max_iter=300,
                    l2_regularization=10.0,
                    min_samples_leaf=10,
                    random_state=RANDOM_STATE,
                )
            ),
        ),
    }


def icc_oneway(values: pd.Series, groups: pd.Series) -> dict[str, float]:
    frame = pd.DataFrame({"y": values.astype(float), "g": groups.astype(str)}).dropna()
    grouped = frame.groupby("g")["y"]
    n_groups = grouped.ngroups
    n = len(frame)
    if n_groups < 2 or n <= n_groups:
        return {"icc1": float("nan"), "between_share": float("nan"), "within_share": float("nan")}

    grand = frame["y"].mean()
    sizes = grouped.size()
    means = grouped.mean()
    ss_between = float(((means - grand) ** 2 * sizes).sum())
    ss_within = float(grouped.apply(lambda s: ((s - s.mean()) ** 2).sum()).sum())
    df_between = n_groups - 1
    df_within = n - n_groups
    ms_between = ss_between / df_between if df_between else float("nan")
    ms_within = ss_within / df_within if df_within else float("nan")
    k_bar = (n - (sizes.pow(2).sum() / n)) / (n_groups - 1)
    denom = ms_between + (k_bar - 1.0) * ms_within
    icc = (ms_between - ms_within) / denom if abs(denom) > 1e-12 else float("nan")
    total = ss_between + ss_within
    return {
        "icc1": float(icc),
        "between_share": float(ss_between / total) if total > 0 else float("nan"),
        "within_share": float(ss_within / total) if total > 0 else float("nan"),
    }


def campaign_atlas(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    agg_map = {
        "ductility_estimate": ["count", "mean", "median", "std", "min", "max"],
        "phys_axial_ratio": ["mean", "std"],
        "phys_shear_span": ["mean", "std"],
        "phys_confinement": ["mean", "std"],
        "rho_long": ["mean", "std"],
        "rho_trans": ["mean", "std"],
        "fc_MPa": ["mean", "std"],
        "fy_long_MPa": ["mean", "std"],
    }
    atlas = df.groupby("source_group").agg(agg_map)
    atlas.columns = [
        "n" if c == ("ductility_estimate", "count") else f"{c[0]}_{c[1]}" for c in atlas.columns
    ]
    atlas = atlas.reset_index()
    atlas["ductility_cv"] = atlas["ductility_estimate_std"] / atlas["ductility_estimate_mean"].replace(0, np.nan)
    atlas = atlas.sort_values("ductility_estimate_mean", ascending=False).reset_index(drop=True)

    icc_rows = []
    variables = []
    for col in ["ductility_estimate"] + MECHANIC_COLS + PHYS_COLS:
        if col not in variables:
            variables.append(col)
    for col in variables:
        res = icc_oneway(df[col], df["source_group"])
        icc_rows.append(
            {
                "variable": col,
                "label": LABELS.get(col, col),
                "icc1": res["icc1"],
                "between_share": res["between_share"],
                "within_share": res["within_share"],
                "n": len(df),
                "groups": df["source_group"].nunique(),
            }
        )
    icc = pd.DataFrame(icc_rows).sort_values("icc1", ascending=False)
    return atlas, icc


def run_logo(df: pd.DataFrame, models: dict[str, tuple[list[str], Callable[[], object]]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = df["ductility_estimate"].astype(float).to_numpy()
    groups = df["source_group"].astype(str).to_numpy()
    pred_frames = []
    global_rows = []
    group_rows = []

    unique_groups = sorted(df["source_group"].astype(str).unique())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for model_name, (cols, factory) in models.items():
            oof = np.full(len(df), np.nan)
            for held in unique_groups:
                test_mask = groups == held
                train_mask = ~test_mask
                model = factory()
                model.fit(df.loc[train_mask, cols], y[train_mask])
                oof[test_mask] = model.predict(df.loc[test_mask, cols])

            global_rows.append({"model": model_name, "protocol": "LOCO", **metrics(y, oof)})
            tmp = df[["filename", "specimen_ref", "source_group", "ductility_estimate"]].copy()
            tmp["model"] = model_name
            tmp["prediction"] = oof
            tmp["residual"] = tmp["prediction"] - tmp["ductility_estimate"]
            pred_frames.append(tmp)

            for held in unique_groups:
                mask = groups == held
                y_g = y[mask]
                p_g = oof[mask]
                sub = df.loc[mask]
                row = {
                    "model": model_name,
                    "held_out_campaign": held,
                    "n": int(mask.sum()),
                    "observed_mean": float(np.mean(y_g)),
                    "observed_sd": float(np.std(y_g, ddof=1)) if mask.sum() > 1 else float("nan"),
                    "predicted_mean": float(np.mean(p_g)),
                    "predicted_sd": float(np.std(p_g, ddof=1)) if mask.sum() > 1 else float("nan"),
                    "pred_over_obs": float(np.mean(p_g) / np.mean(y_g)) if np.mean(y_g) else float("nan"),
                    **metrics(y_g, p_g),
                    "phys_shear_span_mean": float(sub["phys_shear_span"].mean()),
                    "phys_axial_ratio_mean": float(sub["phys_axial_ratio"].mean()),
                    "phys_confinement_mean": float(sub["phys_confinement"].mean()),
                    "rho_long_mean": float(sub["rho_long"].mean()),
                    "rho_trans_mean": float(sub["rho_trans"].mean()),
                    "fc_MPa_mean": float(sub["fc_MPa"].mean()),
                    "fy_long_MPa_mean": float(sub["fy_long_MPa"].mean()),
                }
                group_rows.append(row)

    return pd.concat(pred_frames, ignore_index=True), pd.DataFrame(global_rows), pd.DataFrame(group_rows)


def source_count_curve(
    df: pd.DataFrame,
    models: dict[str, tuple[list[str], Callable[[], object]]],
    n_reps: int = SOURCE_COUNT_REPS,
) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    groups = np.array(sorted(df["source_group"].astype(str).unique()))
    y_all = df["ductility_estimate"].astype(float).to_numpy()
    rows = []
    k_values = [4, 6, 8, 10, 12, 14]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for k in k_values:
            for rep in range(n_reps):
                train_groups = set(rng.choice(groups, size=k, replace=False).tolist())
                train_mask = df["source_group"].astype(str).isin(train_groups).to_numpy()
                test_mask = ~train_mask
                if train_mask.sum() < 5 or test_mask.sum() < 2:
                    continue
                for model_name, (cols, factory) in models.items():
                    model = factory()
                    model.fit(df.loc[train_mask, cols], y_all[train_mask])
                    pred = model.predict(df.loc[test_mask, cols])
                    row = {
                        "n_train_groups": k,
                        "n_test_groups": int(len(groups) - k),
                        "n_train_specimens": int(train_mask.sum()),
                        "n_test_specimens": int(test_mask.sum()),
                        "rep": rep,
                        "model": model_name,
                        "train_groups": ";".join(sorted(train_groups)),
                        "test_groups": ";".join(sorted(set(groups) - train_groups)),
                        **metrics(y_all[test_mask], pred),
                    }
                    rows.append(row)
    return pd.DataFrame(rows)


def source_bootstrap_pairwise(
    logo_pred: pd.DataFrame,
    reference_model: str = "Dummy mean",
    target_models: list[str] | None = None,
    n_reps: int = BOOTSTRAP_REPS,
) -> pd.DataFrame:
    if target_models is None:
        target_models = [
            "Lasso alpha1 + all",
            "HistGBDT +physics L2=10",
            "ElasticNet alpha1 + physics",
            "HistGBDT base",
        ]
    pred = logo_pred.copy()
    groups = sorted(pred["source_group"].astype(str).unique())
    rng = np.random.default_rng(RANDOM_STATE + 5)
    rows = []

    for model in target_models:
        if model not in set(pred["model"]) or reference_model not in set(pred["model"]):
            continue
        deltas_r2 = []
        deltas_mae = []
        for _ in range(n_reps):
            sampled_groups = rng.choice(groups, size=len(groups), replace=True)
            idx_parts = []
            for g in sampled_groups:
                idx_parts.append(pred.index[(pred["source_group"].astype(str) == g) & (pred["model"] == model)].to_numpy())
            model_idx = np.concatenate(idx_parts)
            # Align reference rows by specimen identity for the sampled groups.
            sampled_keys = pred.loc[model_idx, ["filename", "source_group"]].copy()
            ref_pool = pred[pred["model"] == reference_model][
                ["filename", "source_group", "ductility_estimate", "prediction"]
            ].rename(columns={"prediction": "ref_prediction"})
            model_pool = pred.loc[model_idx, ["filename", "source_group", "ductility_estimate", "prediction"]].rename(
                columns={"prediction": "model_prediction"}
            )
            merged = model_pool.merge(ref_pool, on=["filename", "source_group", "ductility_estimate"], how="left")
            y = merged["ductility_estimate"].to_numpy(dtype=float)
            p_model = merged["model_prediction"].to_numpy(dtype=float)
            p_ref = merged["ref_prediction"].to_numpy(dtype=float)
            deltas_r2.append(safe_r2(y, p_model) - safe_r2(y, p_ref))
            deltas_mae.append(float(mean_absolute_error(y, p_model) - mean_absolute_error(y, p_ref)))
        deltas_r2 = np.asarray(deltas_r2, dtype=float)
        deltas_mae = np.asarray(deltas_mae, dtype=float)
        rows.append(
            {
                "model": model,
                "reference": reference_model,
                "delta_R2_mean": float(np.nanmean(deltas_r2)),
                "delta_R2_q025": float(np.nanquantile(deltas_r2, 0.025)),
                "delta_R2_q975": float(np.nanquantile(deltas_r2, 0.975)),
                "P_delta_R2_gt_0": float(np.nanmean(deltas_r2 > 0)),
                "delta_MAE_mean": float(np.nanmean(deltas_mae)),
                "delta_MAE_q025": float(np.nanquantile(deltas_mae, 0.025)),
                "delta_MAE_q975": float(np.nanquantile(deltas_mae, 0.975)),
                "P_delta_MAE_lt_0": float(np.nanmean(deltas_mae < 0)),
                "n_reps": int(n_reps),
            }
        )
    return pd.DataFrame(rows)


def feature_taxonomy(icc: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "feature": "phys_shear_span",
            "label": "Shear-span ratio",
            "group": "Demand / geometry",
            "engineering_logic": "Flexure-shear deformation partition and plastic-hinge demand.",
            "expected_effect": "Higher values generally support flexure-dominated ductility, but only inside comparable failure regimes.",
            "transfer_risk_basis": "Often fixed by a campaign's specimen geometry and target failure mode.",
        },
        {
            "feature": "phys_axial_ratio",
            "label": "Axial-load ratio",
            "group": "Demand / geometry",
            "engineering_logic": "Compression demand, P-delta sensitivity and neutral-axis depth.",
            "expected_effect": "High axial demand tends to reduce curvature ductility; low-to-moderate effects can be non-monotonic.",
            "transfer_risk_basis": "Campaigns frequently test discrete axial-load levels.",
        },
        {
            "feature": "fc_MPa",
            "label": "Concrete strength",
            "group": "Section resistance",
            "engineering_logic": "Core strength, cover crushing and confinement effectiveness.",
            "expected_effect": "Mixed; interacts with confinement and axial load.",
            "transfer_risk_basis": "Material batches are campaign-specific.",
        },
        {
            "feature": "fy_long_MPa",
            "label": "Steel yield strength",
            "group": "Section resistance",
            "engineering_logic": "Yield curvature and flexural strength.",
            "expected_effect": "Secondary direct effect; important through mechanical reinforcement ratio.",
            "transfer_risk_basis": "Steel grade varies by country, era and laboratory stock.",
        },
        {
            "feature": "rho_long",
            "label": "Longitudinal reinforcement ratio",
            "group": "Section resistance",
            "engineering_logic": "Neutral-axis depth and post-yield flexural capacity.",
            "expected_effect": "Mixed; can increase strength while reducing curvature ductility if over-reinforced.",
            "transfer_risk_basis": "Campaign design matrices often sweep reinforcement ratios.",
        },
        {
            "feature": "rho_trans",
            "label": "Transverse reinforcement ratio",
            "group": "Ductility mechanism",
            "engineering_logic": "Core confinement and shear resistance.",
            "expected_effect": "Positive for ductility when definition is consistent and failure mode is comparable.",
            "transfer_risk_basis": "Detailing era and ratio definitions are heterogeneous; R04 warns definition mapping is unresolved.",
        },
        {
            "feature": "phys_confinement",
            "label": "Confinement index",
            "group": "Ductility mechanism",
            "engineering_logic": "Transverse steel contribution normalized by concrete strength.",
            "expected_effect": "Positive, but definition-sensitive.",
            "transfer_risk_basis": "Derived from rho_trans; vulnerable to source-specific reporting conventions.",
        },
        {
            "feature": "phys_n_conf",
            "label": "Axial x confinement",
            "group": "Interaction / source risk",
            "engineering_logic": "Competing axial compression and confinement effects.",
            "expected_effect": "Nonlinear interaction; not a one-way causal coefficient in this small dataset.",
            "transfer_risk_basis": "Combines two campaign-structured variables.",
        },
        {
            "feature": "phys_flexure",
            "label": "Flexure index",
            "group": "Interaction / source risk",
            "engineering_logic": "Mechanical longitudinal reinforcement relative to axial demand.",
            "expected_effect": "Mixed; proxy for flexural regime rather than direct ductility law.",
            "transfer_risk_basis": "High if source campaigns occupy narrow flexural-design regimes.",
        },
    ]
    out = pd.DataFrame(rows)
    icc_sub = (
        icc[["variable", "icc1", "between_share"]]
        .drop_duplicates("variable")
        .rename(columns={"variable": "feature"})
    )
    out = out.merge(icc_sub, on="feature", how="left")
    target_icc = float(icc.loc[icc["variable"] == "ductility_estimate", "icc1"].iloc[0])
    out["target_icc_reference"] = target_icc
    out["risk_level"] = np.where(
        out["icc1"] >= target_icc + 0.20,
        "High",
        np.where(out["icc1"] >= target_icc, "Medium-high", "Moderate"),
    )
    return out.sort_values(["risk_level", "icc1"], ascending=[True, False])


def plot_campaign_domain_atlas(df: pd.DataFrame, atlas: pd.DataFrame, icc: pd.DataFrame) -> None:
    order = atlas["source_group"].tolist()
    idx = {g: i for i, g in enumerate(order)}
    colors = {
        "blue": "#3b73b9",
        "teal": "#3c9d8f",
        "red": "#c44e52",
        "orange": "#d18f32",
        "gray": "#6b7280",
        "light": "#eef2f5",
        "dark": "#1f2937",
    }
    fig = plt.figure(figsize=(7.4, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    rng = np.random.default_rng(RANDOM_STATE)
    for g in order:
        y = df.loc[df["source_group"] == g, "ductility_estimate"].astype(float).to_numpy()
        x = np.full(len(y), idx[g]) + rng.normal(0, 0.055, size=len(y))
        ax_a.scatter(x, y, s=18, color=colors["blue"], alpha=0.75, linewidth=0)
        q1, med, q3 = np.percentile(y, [25, 50, 75])
        ax_a.vlines(idx[g], y.min(), y.max(), color=colors["gray"], linewidth=0.6, alpha=0.55)
        ax_a.add_patch(
            plt.Rectangle((idx[g] - 0.22, q1), 0.44, q3 - q1, facecolor="#d8e6f3", edgecolor=colors["blue"], lw=0.7)
        )
        ax_a.hlines(med, idx[g] - 0.22, idx[g] + 0.22, color=colors["red"], lw=1.0)
    ax_a.set_xticks(range(len(order)))
    ax_a.set_xticklabels(order, rotation=55, ha="right")
    ax_a.set_ylabel("Displacement ductility")
    ax_a.set_title("A  Ductility distribution by campaign", loc="left", fontweight="bold")
    ax_a.grid(axis="y", color="#e5e7eb", lw=0.5)

    heat_cols = ["phys_shear_span", "phys_axial_ratio", "phys_confinement", "rho_long", "rho_trans", "fc_MPa"]
    means = df.groupby("source_group")[heat_cols].mean().loc[order]
    z = (means - means.mean()) / means.std(ddof=0).replace(0, np.nan)
    im = ax_b.imshow(z.T, aspect="auto", cmap="RdBu_r", vmin=-2.2, vmax=2.2)
    ax_b.set_xticks(range(len(order)))
    ax_b.set_xticklabels(order, rotation=55, ha="right")
    ax_b.set_yticks(range(len(heat_cols)))
    ax_b.set_yticklabels([LABELS[c] for c in heat_cols])
    ax_b.set_title("B  Mechanical-regime heat map", loc="left", fontweight="bold")
    cb = fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.02)
    cb.set_label("Campaign mean z-score")

    icc_show = icc[icc["variable"].isin(["ductility_estimate"] + heat_cols + ["phys_n_conf", "phys_flexure"])].copy()
    icc_show = icc_show.sort_values("icc1", ascending=True)
    ax_c.barh(icc_show["label"], icc_show["icc1"], color="#7aa6c2")
    target_icc = float(icc.loc[icc["variable"] == "ductility_estimate", "icc1"].iloc[0])
    ax_c.axvline(target_icc, color=colors["red"], lw=1.1, ls="--", label="Target ICC")
    ax_c.set_xlim(0, 1.05)
    ax_c.set_xlabel("ICC(1)")
    ax_c.set_title("C  Campaign hierarchy in target and predictors", loc="left", fontweight="bold")
    ax_c.legend(loc="lower right")
    ax_c.grid(axis="x", color="#e5e7eb", lw=0.5)

    X = df[heat_cols].replace([np.inf, -np.inf], np.nan)
    Xs = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(Xs)
    pca_df = df[["source_group", "ductility_estimate"]].copy()
    pca_df["PC1"] = coords[:, 0]
    pca_df["PC2"] = coords[:, 1]
    camp = pca_df.groupby("source_group").agg(PC1=("PC1", "mean"), PC2=("PC2", "mean"), n=("PC1", "size"), mu=("ductility_estimate", "mean"))
    sc = ax_d.scatter(
        camp["PC1"],
        camp["PC2"],
        s=22 + camp["n"] * 10,
        c=camp["mu"],
        cmap="viridis",
        edgecolor="white",
        linewidth=0.7,
        alpha=0.92,
    )
    for g, row in camp.iterrows():
        ax_d.text(row["PC1"], row["PC2"], str(row["n"]), ha="center", va="center", fontsize=6, color="white")
    ax_d.axhline(0, color="#d1d5db", lw=0.6)
    ax_d.axvline(0, color="#d1d5db", lw=0.6)
    ax_d.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}%)")
    ax_d.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}%)")
    ax_d.set_title("D  Campaign centroids in mechanics space", loc="left", fontweight="bold")
    cb2 = fig.colorbar(sc, ax=ax_d, fraction=0.046, pad=0.02)
    cb2.set_label("Mean ductility")
    save_figure(fig, FIGURES / "R05_campaign_domain_atlas")


def plot_logo_transfer_map(group_metrics: pd.DataFrame) -> None:
    target_model = "Lasso alpha1 + all"
    colors = {"red": "#c44e52", "blue": "#3b73b9", "gray": "#6b7280", "light": "#f3f4f6"}
    gm_target = group_metrics[group_metrics["model"] == target_model].copy()
    order = gm_target.sort_values("MAE", ascending=False)["held_out_campaign"].tolist()
    models = [
        "Dummy mean",
        "Lasso alpha1 + all",
        "ElasticNet alpha1 + physics",
        "DecisionTree-3 + all",
        "HistGBDT base",
        "HistGBDT +physics L2=10",
    ]
    fig = plt.figure(figsize=(7.4, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.15], height_ratios=[1.0, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    sc = ax_a.scatter(
        gm_target["observed_mean"],
        gm_target["predicted_mean"],
        s=28 + gm_target["n"] * 12,
        c=gm_target["MAE"],
        cmap="magma_r",
        edgecolor="white",
        linewidth=0.7,
    )
    lo = min(gm_target["observed_mean"].min(), gm_target["predicted_mean"].min()) * 0.75
    hi = max(gm_target["observed_mean"].max(), gm_target["predicted_mean"].max()) * 1.05
    ax_a.plot([lo, hi], [lo, hi], color="#9ca3af", lw=0.8, ls="--")
    for _, row in gm_target.iterrows():
        if row["MAE"] >= gm_target["MAE"].quantile(0.75):
            ax_a.annotate(
                row["held_out_campaign"],
                (row["observed_mean"], row["predicted_mean"]),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=5.5,
            )
    ax_a.set_xlim(lo, hi)
    ax_a.set_ylim(lo, hi)
    ax_a.set_xlabel("Observed campaign mean ductility")
    ax_a.set_ylabel("Predicted campaign mean ductility")
    ax_a.set_title(f"A  LOCO campaign mean transfer ({target_model})", loc="left", fontweight="bold")
    cb = fig.colorbar(sc, ax=ax_a, fraction=0.046, pad=0.02)
    cb.set_label("MAE")

    heat = group_metrics[group_metrics["model"].isin(models)].pivot(index="model", columns="held_out_campaign", values="MAE")
    heat = heat.loc[models, order]
    im = ax_b.imshow(heat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=np.nanpercentile(heat.to_numpy(), 95))
    ax_b.set_yticks(range(len(models)))
    ax_b.set_yticklabels(models)
    ax_b.set_xticks(range(len(order)))
    ax_b.set_xticklabels(order, rotation=55, ha="right")
    ax_b.set_title("B  Held-out campaign MAE by model", loc="left", fontweight="bold")
    cb2 = fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.02)
    cb2.set_label("MAE")

    bias = gm_target.set_index("held_out_campaign").loc[order]["bias"]
    ax_c.bar(range(len(order)), bias, color=[colors["red"] if v > 0 else colors["blue"] for v in bias])
    ax_c.axhline(0, color="#111827", lw=0.8)
    ax_c.set_xticks(range(len(order)))
    ax_c.set_xticklabels(order, rotation=55, ha="right")
    ax_c.set_ylabel("Prediction bias")
    ax_c.set_title("C  Campaign-level bias", loc="left", fontweight="bold")
    ax_c.grid(axis="y", color="#e5e7eb", lw=0.5)

    mech_cols = ["phys_shear_span_mean", "phys_axial_ratio_mean", "phys_confinement_mean", "rho_long_mean", "fc_MPa_mean"]
    mech_labels = ["Shear-span", "Axial ratio", "Confinement", "Long. reinf.", "Concrete strength"]
    mech = gm_target.set_index("held_out_campaign").loc[order, mech_cols]
    z = (mech - mech.mean()) / mech.std(ddof=0).replace(0, np.nan)
    im2 = ax_d.imshow(z.T, aspect="auto", cmap="RdBu_r", vmin=-2.2, vmax=2.2)
    ax_d.set_xticks(range(len(order)))
    ax_d.set_xticklabels(order, rotation=55, ha="right")
    ax_d.set_yticks(range(len(mech_labels)))
    ax_d.set_yticklabels(mech_labels)
    ax_d.set_title("D  Held-out mechanical regime", loc="left", fontweight="bold")
    cb3 = fig.colorbar(im2, ax=ax_d, fraction=0.046, pad=0.02)
    cb3.set_label("Campaign z-score")
    save_figure(fig, FIGURES / "R05_logo_transfer_map")


def plot_source_count_curve(curve: pd.DataFrame) -> pd.DataFrame:
    summary = (
        curve.groupby(["n_train_groups", "model"])
        .agg(
            R2_median=("R2", "median"),
            R2_q05=("R2", lambda x: np.nanquantile(x, 0.05)),
            R2_q25=("R2", lambda x: np.nanquantile(x, 0.25)),
            R2_q75=("R2", lambda x: np.nanquantile(x, 0.75)),
            R2_q95=("R2", lambda x: np.nanquantile(x, 0.95)),
            RMSE_median=("RMSE", "median"),
            MAE_median=("MAE", "median"),
            n_runs=("R2", "size"),
        )
        .reset_index()
    )
    models = [
        "Dummy mean",
        "Lasso alpha1 + all",
        "ElasticNet alpha1 + physics",
        "DecisionTree-3 + all",
        "HistGBDT base",
        "HistGBDT +physics L2=10",
    ]
    palette = {
        "Dummy mean": "#6b7280",
        "Lasso alpha1 + all": "#2f8f74",
        "ElasticNet alpha1 + physics": "#5aa469",
        "DecisionTree-3 + all": "#d18f32",
        "HistGBDT base": "#c44e52",
        "HistGBDT +physics L2=10": "#7b61b9",
    }
    fig, ax = plt.subplots(figsize=(7.2, 4.5), constrained_layout=True)
    for model in models:
        sub = summary[summary["model"] == model].sort_values("n_train_groups")
        if sub.empty:
            continue
        x = sub["n_train_groups"].to_numpy(dtype=float)
        med = sub["R2_median"].to_numpy(dtype=float)
        q25 = sub["R2_q25"].to_numpy(dtype=float)
        q75 = sub["R2_q75"].to_numpy(dtype=float)
        ax.fill_between(x, q25, q75, color=palette[model], alpha=0.18, linewidth=0)
        ax.plot(x, med, marker="o", ms=3.5, lw=1.2, color=palette[model], label=model)
    ax.axhline(0, color="#111827", lw=0.9, ls="--")
    ax.set_xlabel("Number of source campaigns used for training")
    ax.set_ylabel("Transfer R2 on unseen campaigns")
    ax.set_title("Source-count learning curve: source diversity controls transfer risk", loc="left", fontweight="bold")
    ax.set_ylim(-1.25, 0.45)
    ax.text(
        0.99,
        0.03,
        "Lines: median across 100 source draws; bands: interquartile range",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.3,
        color="#4b5563",
    )
    ax.grid(axis="y", color="#e5e7eb", lw=0.5)
    ax.legend(ncol=2, fontsize=6.5, loc="best")
    save_figure(fig, FIGURES / "R05_source_count_learning_curve")
    return summary


def plot_feature_taxonomy(tax: pd.DataFrame) -> None:
    group_order = ["Demand / geometry", "Section resistance", "Ductility mechanism", "Interaction / source risk"]
    group_colors = {
        "Demand / geometry": "#3b73b9",
        "Section resistance": "#d18f32",
        "Ductility mechanism": "#2f8f74",
        "Interaction / source risk": "#7b61b9",
    }
    tax = tax.copy()
    tax["group_rank"] = tax["group"].map({g: i for i, g in enumerate(group_order)})
    tax = tax.sort_values(["group_rank", "icc1"], ascending=[True, False])
    y = np.arange(len(tax))
    logic_short = {
        "Shear-span ratio": "Flexure-shear\nregime",
        "Axial-load ratio": "Compression\nand P-delta",
        "Concrete strength": "Core/cover\nstrength",
        "Steel yield strength": "Yield\ncurvature",
        "Longitudinal reinforcement ratio": "Neutral-axis\ncontrol",
        "Transverse reinforcement ratio": "Confinement\nand shear",
        "Confinement index": "Core\nconfinement",
        "Axial x confinement": "Coupled\ninteraction",
        "Flexure index": "Flexural\nregime proxy",
    }
    effect_short = {
        "Shear-span ratio": "Regime-\ndependent +",
        "Axial-load ratio": "High N\nreduces",
        "Concrete strength": "Mixed /\ninteraction",
        "Steel yield strength": "Secondary /\ninteraction",
        "Longitudinal reinforcement ratio": "Mixed\ncapacity-ductility",
        "Transverse reinforcement ratio": "Positive if\ndefinition matches",
        "Confinement index": "Positive but\ndefinition-sensitive",
        "Axial x confinement": "Nonlinear\ncoupling",
        "Flexure index": "Mixed\nproxy",
    }
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(7.4, 4.9),
        gridspec_kw={"width_ratios": [1.0, 1.35]},
        constrained_layout=True,
    )
    ax_a.barh(y, tax["icc1"], color=[group_colors[g] for g in tax["group"]], alpha=0.85)
    target_icc = float(tax["target_icc_reference"].iloc[0])
    ax_a.axvline(target_icc, color="#c44e52", lw=1.0, ls="--", label="Ductility ICC")
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(tax["label"])
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 1.05)
    ax_a.set_xlabel("Campaign ICC(1)")
    ax_a.set_title("A  Transfer-risk carriers", loc="left", fontweight="bold")
    ax_a.grid(axis="x", color="#e5e7eb", lw=0.5)
    ax_a.legend(loc="lower right")

    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(-1.1, len(tax) - 0.5)
    ax_b.invert_yaxis()
    ax_b.axis("off")
    ax_b.text(0.0, -1.02, "B  Engineering feature logic", fontsize=10, fontweight="bold")
    headers = [("Mechanics group", 0.02), ("Logic", 0.37), ("Expected effect", 0.61), ("Risk", 0.86)]
    for h, x in headers:
        ax_b.text(x, -0.56, h, fontsize=7, fontweight="bold", transform=ax_b.transData)
    for i, (_, row) in enumerate(tax.iterrows()):
        ax_b.add_patch(plt.Rectangle((0.01, i - 0.33), 0.30, 0.60, color=group_colors[row["group"]], alpha=0.16, lw=0))
        ax_b.text(0.025, i, row["group"].replace(" / ", "\n"), va="center", fontsize=5.6, color="#111827")
        ax_b.text(0.37, i, logic_short[row["label"]], va="center", fontsize=5.9, color="#111827")
        ax_b.text(0.61, i, effect_short[row["label"]], va="center", fontsize=5.9, color="#111827")
        risk_color = {"High": "#c44e52", "Medium-high": "#d18f32", "Moderate": "#6b7280"}[row["risk_level"]]
        ax_b.add_patch(plt.Rectangle((0.85, i - 0.21), 0.13, 0.42, color=risk_color, alpha=0.9, lw=0))
        ax_b.text(0.915, i, row["risk_level"].replace("Medium-high", "Med-high"), va="center", ha="center", fontsize=5.3, color="white")
    save_figure(fig, FIGURES / "R05_feature_taxonomy")


def write_summary(
    atlas: pd.DataFrame,
    icc: pd.DataFrame,
    logo_global: pd.DataFrame,
    logo_group: pd.DataFrame,
    source_summary: pd.DataFrame,
    tax: pd.DataFrame,
    pairwise: pd.DataFrame,
) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    target_icc = float(icc.loc[icc["variable"] == "ductility_estimate", "icc1"].iloc[0])
    best_logo = logo_global.sort_values("R2", ascending=False).iloc[0]
    lasso_logo = logo_global[logo_global["model"] == "Lasso alpha1 + all"].iloc[0]
    hard_campaigns = (
        logo_group[logo_group["model"] == "Lasso alpha1 + all"]
        .sort_values("MAE", ascending=False)
        .head(5)[["held_out_campaign", "n", "observed_mean", "predicted_mean", "MAE", "bias", "phys_shear_span_mean", "phys_axial_ratio_mean"]]
    )
    curve_best = source_summary.sort_values("R2_median", ascending=False).groupby("n_train_groups").head(1)

    lines = [
        "# R05 Source-domain Transfer Analysis Summary",
        "",
        "Date: 2026-06-01",
        "",
        "## Data",
        f"- Specimens: {int(atlas['n'].sum())}",
        f"- Campaigns: {len(atlas)}",
        f"- Target ICC(1): {target_icc:.3f}",
        "",
        "## LOGO transfer",
        f"- Best LOCO global point estimate: {best_logo['model']} R2 = {best_logo['R2']:.3f}, MAE = {best_logo['MAE']:.3f}.",
        f"- Lasso alpha1 + all LOCO: R2 = {lasso_logo['R2']:.3f}, MAE = {lasso_logo['MAE']:.3f}, bias = {lasso_logo['bias']:.3f}.",
        "- Hardest held-out campaigns for Lasso alpha1 + all:",
        hard_campaigns.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Source-count curve",
        "The table below reports the best median R2 model at each number of source campaigns used for training:",
        curve_best[["n_train_groups", "model", "R2_median", "R2_q25", "R2_q75", "n_runs"]].to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Source-bootstrap pairwise comparisons against dummy",
        pairwise.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Feature taxonomy",
        tax[["label", "group", "icc1", "risk_level", "transfer_risk_basis"]].to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Interpretation boundary",
        "- These results support a mechanics-aware source-domain transfer narrative.",
        "- They do not establish deployment-grade ductility prediction.",
        "- The current feature set lacks failure-mode labels, loading-history descriptors and fully verified empirical-formula domains.",
        "- `rho_trans` / confinement interpretation remains definition-sensitive per R04.",
    ]
    (RESULTS / "r05_source_domain_transfer_summary.md").write_text("\n".join(lines), encoding="utf-8")

    summary_json = {
        "n_specimens": int(atlas["n"].sum()),
        "n_campaigns": int(len(atlas)),
        "target_icc1": target_icc,
        "best_logo_model": best_logo.to_dict(),
        "lasso_logo": lasso_logo.to_dict(),
        "files": {
            "campaign_atlas": "results/r05_campaign_domain_atlas.csv",
            "icc": "results/r05_campaign_feature_icc.csv",
            "logo_predictions": "results/r05_logo_oof_predictions.csv",
            "logo_global": "results/r05_logo_global_metrics.csv",
            "logo_campaign": "results/r05_logo_campaign_transfer_map.csv",
            "source_count": "results/r05_source_count_learning_curve.csv",
            "source_count_summary": "results/r05_source_count_learning_curve_summary.csv",
            "source_bootstrap_pairwise": "results/r05_logo_pairwise_source_bootstrap.csv",
            "feature_taxonomy": "results/r05_feature_taxonomy.csv",
            "figures": [
                "upgraded_figures/R05_campaign_domain_atlas.pdf",
                "upgraded_figures/R05_logo_transfer_map.pdf",
                "upgraded_figures/R05_source_count_learning_curve.pdf",
                "upgraded_figures/R05_feature_taxonomy.pdf",
            ],
        },
    }
    (RESULTS / "r05_source_domain_transfer_summary.json").write_text(
        json.dumps(summary_json, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    set_style()

    df = load_data()
    atlas, icc = campaign_atlas(df)
    models = make_models()
    logo_pred, logo_global, logo_group = run_logo(df, models)
    source_curve = source_count_curve(df, models)
    pairwise = source_bootstrap_pairwise(logo_pred)
    tax = feature_taxonomy(icc)

    atlas.to_csv(RESULTS / "r05_campaign_domain_atlas.csv", index=False)
    icc.to_csv(RESULTS / "r05_campaign_feature_icc.csv", index=False)
    logo_pred.to_csv(RESULTS / "r05_logo_oof_predictions.csv", index=False)
    logo_global.to_csv(RESULTS / "r05_logo_global_metrics.csv", index=False)
    logo_group.to_csv(RESULTS / "r05_logo_campaign_transfer_map.csv", index=False)
    source_curve.to_csv(RESULTS / "r05_source_count_learning_curve.csv", index=False)
    pairwise.to_csv(RESULTS / "r05_logo_pairwise_source_bootstrap.csv", index=False)
    tax.to_csv(RESULTS / "r05_feature_taxonomy.csv", index=False)

    plot_campaign_domain_atlas(df, atlas, icc)
    plot_logo_transfer_map(logo_group)
    source_summary = plot_source_count_curve(source_curve)
    source_summary.to_csv(RESULTS / "r05_source_count_learning_curve_summary.csv", index=False)
    plot_feature_taxonomy(tax)
    write_summary(atlas, icc, logo_global, logo_group, source_summary, tax, pairwise)

    print("R05 source-domain transfer analysis complete")
    print(f"Specimens: {len(df)}; campaigns: {df['source_group'].nunique()}")
    print(logo_global.sort_values("R2", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
