"""
R02 method hardening for the RC column ductility manuscript.

Adds leakage-safe baselines, LOGO checks, group-bootstrap uncertainty,
LASSO coefficient stability, learning-curve diagnostics, and publication
candidate figures. This script uses only the model-ready derived dataset.
"""
from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "processed" / "rc_ml_dataset.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "upgraded_figures"
RANDOM_STATE = 42
N_SPLITS = 5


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
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.frameon": False,
        }
    )


def save_figure(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV)
    df = df[df["ductility_estimate"].notna() & (df["ductility_estimate"].astype(float) > 0)].copy()
    counts = df["source_group"].value_counts()
    valid = counts[counts >= 2].index
    df = df[df["source_group"].isin(valid)].copy()
    return compute_physics_features(df)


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


def linear_pipeline(estimator) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def tree_pipeline(estimator) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator),
        ]
    )


def make_models() -> dict[str, tuple[list[str], Callable[[], object]]]:
    alphas = np.logspace(-3, 3, 80)
    l1_ratios = [0.15, 0.35, 0.5, 0.7, 0.9, 0.98]
    return {
        "Dummy mean": (BASE_COLS, lambda: Pipeline([("model", DummyRegressor(strategy="mean"))])),
        "OLS + physics": (PHYS_COLS, lambda: linear_pipeline(LinearRegression())),
        "RidgeCV + physics": (PHYS_COLS, lambda: linear_pipeline(RidgeCV(alphas=alphas))),
        "Ridge alpha10 + all": (BASE_COLS + PHYS_COLS, lambda: linear_pipeline(RidgeCV(alphas=[10.0]))),
        "Lasso alpha1 + physics": (
            PHYS_COLS,
            lambda: linear_pipeline(LassoCV(alphas=[1.0], cv=3, max_iter=50000, random_state=RANDOM_STATE)),
        ),
        "Lasso alpha1 + all": (
            BASE_COLS + PHYS_COLS,
            lambda: linear_pipeline(LassoCV(alphas=[1.0], cv=3, max_iter=50000, random_state=RANDOM_STATE)),
        ),
        "LassoCV + physics": (
            PHYS_COLS,
            lambda: linear_pipeline(LassoCV(alphas=alphas, cv=3, max_iter=50000, random_state=RANDOM_STATE)),
        ),
        "ElasticNetCV + physics": (
            PHYS_COLS,
            lambda: linear_pipeline(
                ElasticNetCV(
                    alphas=alphas,
                    l1_ratio=l1_ratios,
                    cv=3,
                    max_iter=50000,
                    random_state=RANDOM_STATE,
                )
            ),
        ),
        "kNN-5 + physics": (PHYS_COLS, lambda: linear_pipeline(KNeighborsRegressor(n_neighbors=5))),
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
        "HistGBDT +physics": (
            BASE_COLS + PHYS_COLS,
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


def get_splitter(protocol: str, groups: pd.Series):
    if protocol == "random":
        return KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    if protocol == "grouped":
        return GroupKFold(n_splits=min(N_SPLITS, groups.nunique()))
    if protocol == "logo":
        return LeaveOneGroupOut()
    raise ValueError(protocol)


def oof_predictions(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    model_factory: Callable[[], object],
    protocol: str,
) -> tuple[np.ndarray, list[dict]]:
    splitter = get_splitter(protocol, groups)
    oof = np.full(len(y), np.nan)
    fold_rows: list[dict] = []
    split_groups = groups if protocol in {"grouped", "logo"} else None
    for fold, (tr, te) in enumerate(splitter.split(X, y, split_groups)):
        model = model_factory()
        model.fit(X.iloc[tr], y.iloc[tr])
        pred = model.predict(X.iloc[te])
        oof[te] = pred
        fold_rows.append(
            {
                "protocol": protocol,
                "fold": fold,
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "test_groups": ";".join(sorted(groups.iloc[te].astype(str).unique())),
                **metrics(y.iloc[te].to_numpy(), pred),
            }
        )
    return oof, fold_rows


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    return {
        "R2": float(r2_score(yt, yp)) if len(yt) >= 2 else float("nan"),
        "RMSE": float(math.sqrt(mean_squared_error(yt, yp))) if len(yt) else float("nan"),
        "MAE": float(mean_absolute_error(yt, yp)) if len(yt) else float("nan"),
    }


def bootstrap_metric_ci(
    df_pred: pd.DataFrame,
    model_names: list[str],
    n_reps: int = 1000,
    seed: int = 20260601,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    groups = np.array(sorted(df_pred["source_group"].unique()))
    rows_r2: list[dict] = []
    rows_delta: list[dict] = []
    target = "LassoCV + physics"
    y_all = df_pred["ductility_estimate"].to_numpy(dtype=float)
    for model in model_names:
        pred_all = df_pred[model].to_numpy(dtype=float)
        vals = []
        for _ in range(n_reps):
            sampled = rng.choice(groups, size=len(groups), replace=True)
            idx = np.concatenate([np.flatnonzero(df_pred["source_group"].to_numpy() == g) for g in sampled])
            vals.append(metrics(y_all[idx], pred_all[idx])["R2"])
        arr = np.array(vals, dtype=float)
        rows_r2.append(
            {
                "model": model,
                "R2_mean": float(np.nanmean(arr)),
                "R2_ci_lo": float(np.nanpercentile(arr, 2.5)),
                "R2_ci_hi": float(np.nanpercentile(arr, 97.5)),
                "P_R2_gt_0": float(np.nanmean(arr > 0)),
            }
        )

    target_pred = df_pred[target].to_numpy(dtype=float)
    for model in model_names:
        if model == target:
            continue
        pred_all = df_pred[model].to_numpy(dtype=float)
        vals = []
        for _ in range(n_reps):
            sampled = rng.choice(groups, size=len(groups), replace=True)
            idx = np.concatenate([np.flatnonzero(df_pred["source_group"].to_numpy() == g) for g in sampled])
            vals.append(metrics(y_all[idx], target_pred[idx])["R2"] - metrics(y_all[idx], pred_all[idx])["R2"])
        arr = np.array(vals, dtype=float)
        rows_delta.append(
            {
                "comparison": f"{target} minus {model}",
                "delta_R2_mean": float(np.nanmean(arr)),
                "delta_R2_ci_lo": float(np.nanpercentile(arr, 2.5)),
                "delta_R2_ci_hi": float(np.nanpercentile(arr, 97.5)),
                "P_delta_gt_0": float(np.nanmean(arr > 0)),
            }
        )
    return pd.DataFrame(rows_r2), pd.DataFrame(rows_delta)


def lasso_feature_stability(df: pd.DataFrame, n_reps: int = 300, seed: int = 20260602) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = np.array(sorted(df["source_group"].unique()))
    coef_rows: list[dict] = []
    x = df[PHYS_COLS]
    y = df["ductility_estimate"].astype(float)
    alphas = np.logspace(-3, 3, 80)
    for rep in range(n_reps):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        idx = np.concatenate([np.flatnonzero(df["source_group"].to_numpy() == g) for g in sampled])
        pipe = linear_pipeline(LassoCV(alphas=alphas, cv=3, max_iter=50000, random_state=RANDOM_STATE + rep))
        pipe.fit(x.iloc[idx], y.iloc[idx])
        coefs = pipe.named_steps["model"].coef_
        for feature, coef in zip(PHYS_COLS, coefs):
            coef_rows.append({"rep": rep, "feature": feature, "coef": float(coef), "selected": abs(coef) > 1e-8})
    out = (
        pd.DataFrame(coef_rows)
        .groupby("feature", as_index=False)
        .agg(
            selection_frequency=("selected", "mean"),
            coef_mean=("coef", "mean"),
            coef_ci_lo=("coef", lambda s: float(np.nanpercentile(s, 2.5))),
            coef_ci_hi=("coef", lambda s: float(np.nanpercentile(s, 97.5))),
        )
        .sort_values("selection_frequency", ascending=False)
    )
    return out


def learning_curve_groups(
    df: pd.DataFrame,
    n_reps: int = 80,
    seed: int = 20260603,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = np.array(sorted(df["source_group"].unique()))
    sizes = [4, 6, 8, 10, 12, 14, len(groups)]
    models = {
        "LassoCV + physics": (PHYS_COLS, make_models()["LassoCV + physics"][1]),
        "HistGBDT base": (BASE_COLS, make_models()["HistGBDT base"][1]),
    }
    rows: list[dict] = []
    for size in sizes:
        reps = 1 if size == len(groups) else n_reps
        for rep in range(reps):
            chosen = groups if size == len(groups) else rng.choice(groups, size=size, replace=False)
            sub = df[df["source_group"].isin(chosen)].copy()
            sub_groups = sub["source_group"]
            y = sub["ductility_estimate"].astype(float)
            if sub_groups.nunique() < 3:
                continue
            for name, (cols, factory) in models.items():
                pred, _ = oof_predictions(sub[cols], y, sub_groups, factory, "grouped")
                rows.append(
                    {
                        "n_groups": int(size),
                        "n_specimens": int(len(sub)),
                        "rep": int(rep),
                        "model": name,
                        **metrics(y.to_numpy(), pred),
                    }
                )
    return pd.DataFrame(rows)


def plot_grouped_r2_forest(point: pd.DataFrame, ci: pd.DataFrame) -> None:
    merged = point.merge(ci, on="model", how="left")
    merged = merged.sort_values("R2", ascending=True)
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    y_pos = np.arange(len(merged))
    colors = ["#1b9e77" if "Lasso" in m else "#4c78a8" if "HistGBDT" in m else "#7f7f7f" for m in merged["model"]]
    x = merged["R2"].to_numpy()
    xerr = np.vstack([x - merged["R2_ci_lo"].to_numpy(), merged["R2_ci_hi"].to_numpy() - x])
    ax.errorbar(x, y_pos, xerr=xerr, fmt="none", ecolor="#555555", elinewidth=0.9, capsize=2.5, zorder=1)
    ax.scatter(x, y_pos, s=30, c=colors, zorder=2)
    ax.axvline(0, color="#b2182b", lw=0.9, ls="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(merged["model"])
    ax.set_xlabel("Grouped CV R2 (point estimate; group-bootstrap 95% CI)")
    ax.set_title("Source-aware performance after leakage-safe preprocessing")
    fig.tight_layout()
    save_figure(fig, FIGURES / "R02_grouped_R2_forest")
    plt.close(fig)


def plot_delta_forest(delta: pd.DataFrame) -> None:
    d = delta.sort_values("delta_R2_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    y_pos = np.arange(len(d))
    x = d["delta_R2_mean"].to_numpy()
    xerr = np.vstack([x - d["delta_R2_ci_lo"].to_numpy(), d["delta_R2_ci_hi"].to_numpy() - x])
    ax.errorbar(x, y_pos, xerr=xerr, fmt="o", color="#1b9e77", ecolor="#555555", elinewidth=0.9, capsize=2.5)
    ax.axvline(0, color="#b2182b", lw=0.9, ls="--")
    labels = [s.replace("LassoCV + physics minus ", "") for s in d["comparison"]]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Delta R2 relative to LassoCV + physics (group bootstrap 95% CI)")
    ax.set_title("Relative advantage is stronger than absolute positive R2")
    fig.tight_layout()
    save_figure(fig, FIGURES / "R02_delta_R2_forest")
    plt.close(fig)


def plot_feature_stability(stab: pd.DataFrame) -> None:
    d = stab.sort_values("selection_frequency", ascending=True)
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    ax.barh(np.arange(len(d)), d["selection_frequency"], color="#1b9e77", alpha=0.85)
    ax.set_yticks(np.arange(len(d)))
    ax.set_yticklabels(d["feature"].str.replace("phys_", "", regex=False))
    ax.set_xlim(0, 1)
    ax.set_xlabel("Selection frequency in campaign bootstrap")
    ax.set_title("LASSO physics-feature stability")
    for i, v in enumerate(d["selection_frequency"]):
        ax.text(min(v + 0.02, 0.98), i, f"{v:.2f}", va="center", fontsize=6.5)
    fig.tight_layout()
    save_figure(fig, FIGURES / "R02_lasso_feature_stability")
    plt.close(fig)


def plot_learning_curve(lc: pd.DataFrame) -> None:
    summ = (
        lc.groupby(["model", "n_groups"], as_index=False)
        .agg(R2_mean=("R2", "mean"), R2_lo=("R2", lambda s: np.nanpercentile(s, 10)), R2_hi=("R2", lambda s: np.nanpercentile(s, 90)))
        .sort_values("n_groups")
    )
    fig, ax = plt.subplots(figsize=(5.9, 3.8))
    palette = {"LassoCV + physics": "#1b9e77", "HistGBDT base": "#4c78a8"}
    for model, sub in summ.groupby("model"):
        ax.plot(sub["n_groups"], sub["R2_mean"], marker="o", lw=1.3, color=palette.get(model, "#555555"), label=model)
        ax.fill_between(sub["n_groups"], sub["R2_lo"], sub["R2_hi"], color=palette.get(model, "#555555"), alpha=0.16, lw=0)
    ax.axhline(0, color="#b2182b", lw=0.9, ls="--")
    ax.set_xlabel("Number of source campaigns retained")
    ax.set_ylabel("Grouped CV R2")
    ax.set_title("Learning-curve stress test by campaign count")
    ax.legend(loc="best")
    fig.tight_layout()
    save_figure(fig, FIGURES / "R02_group_learning_curve")
    plt.close(fig)


def main() -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    set_style()
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = load_data()
    y = df["ductility_estimate"].astype(float)
    groups = df["source_group"].astype(str)
    models = make_models()

    perf_rows: list[dict] = []
    fold_rows: list[dict] = []
    pred_frame = df[["filename", "specimen_ref", "source_group", "ductility_estimate"]].reset_index(drop=True).copy()

    for name, (cols, factory) in models.items():
        for protocol in ["random", "grouped", "logo"]:
            pred, folds = oof_predictions(df[cols], y, groups, factory, protocol)
            perf_rows.append({"model": name, "protocol": protocol, **metrics(y.to_numpy(), pred)})
            fold_rows.extend([{**r, "model": name} for r in folds])
            if protocol == "grouped":
                pred_frame[name] = pred

    perf = pd.DataFrame(perf_rows)
    folds = pd.DataFrame(fold_rows)
    grouped_point = perf[perf["protocol"] == "grouped"].copy()
    model_names = grouped_point["model"].tolist()
    r2_ci, delta_ci = bootstrap_metric_ci(pred_frame, model_names, n_reps=1000)
    stability = lasso_feature_stability(df, n_reps=300)
    lc = learning_curve_groups(df, n_reps=80)

    perf.to_csv(RESULTS / "r02_method_hardening_performance.csv", index=False)
    folds.to_csv(RESULTS / "r02_method_hardening_fold_metrics.csv", index=False)
    pred_frame.to_csv(RESULTS / "r02_method_hardening_grouped_oof_predictions.csv", index=False)
    r2_ci.to_csv(RESULTS / "r02_group_bootstrap_r2_ci.csv", index=False)
    delta_ci.to_csv(RESULTS / "r02_group_bootstrap_delta_ci.csv", index=False)
    stability.to_csv(RESULTS / "r02_lasso_feature_stability.csv", index=False)
    lc.to_csv(RESULTS / "r02_learning_curve_by_campaign.csv", index=False)

    plot_grouped_r2_forest(grouped_point, r2_ci)
    plot_delta_forest(delta_ci)
    plot_feature_stability(stability)
    plot_learning_curve(lc)

    best_grouped = grouped_point.sort_values("R2", ascending=False).head(5)
    lasso_row = grouped_point[grouped_point["model"] == "LassoCV + physics"].iloc[0].to_dict()
    summary = {
        "n_specimens": int(len(df)),
        "n_source_groups": int(groups.nunique()),
        "headline": {
            "lasso_grouped_R2": lasso_row["R2"],
            "lasso_grouped_RMSE": lasso_row["RMSE"],
            "best_grouped_models": best_grouped[["model", "R2", "RMSE", "MAE"]].to_dict(orient="records"),
        },
        "files": {
            "performance": "results/r02_method_hardening_performance.csv",
            "fold_metrics": "results/r02_method_hardening_fold_metrics.csv",
            "group_bootstrap_r2_ci": "results/r02_group_bootstrap_r2_ci.csv",
            "group_bootstrap_delta_ci": "results/r02_group_bootstrap_delta_ci.csv",
            "feature_stability": "results/r02_lasso_feature_stability.csv",
            "learning_curve": "results/r02_learning_curve_by_campaign.csv",
            "figures": [
                "upgraded_figures/R02_grouped_R2_forest.pdf",
                "upgraded_figures/R02_delta_R2_forest.pdf",
                "upgraded_figures/R02_lasso_feature_stability.pdf",
                "upgraded_figures/R02_group_learning_curve.pdf",
            ],
        },
        "interpretation_boundary": (
            "These are leakage-safe supplementary diagnostics on the current 79 labelled specimens. "
            "They support relative model comparison and small-n diagnosis, not deployment-grade external validity."
        ),
    }
    (RESULTS / "r02_method_hardening_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
