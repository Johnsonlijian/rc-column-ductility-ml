"""R08 EESD increment: source-domain transfer-risk diagnostics.

This script adds three evidence-bound analyses for the RC-column ductility
manuscript:

1. Mechanical-domain distance between each held-out campaign and the remaining
   source campaigns.
2. Mechanical-regime proxy stratification of LOGO transfer errors.
3. Coverage-aware source selection experiments for a low-capacity Lasso model.

All outputs are derived from the project dataset and prior R05 LOGO outputs.
No synthetic or AI-generated scientific data are used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import itertools
import math
import warnings

import numpy as np
import pandas as pd

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import gridspec

from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_DIR / "data" / "processed" / "rc_ml_dataset.csv"
LOGO_FILE = PROJECT_DIR / "results" / "r05_logo_campaign_transfer_map.csv"
OUT_DIR = PROJECT_DIR / "results"
FIG_DIR = PROJECT_DIR / ("figures" if (PROJECT_DIR / "figures").exists() else "upgraded_figures")

RNG_SEED = 20260602
FOCUS_MODEL = "Lasso alpha1 + all"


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
        "legend.frameon": False,
        "figure.dpi": 160,
    }
)


PALETTE = {
    "neutral": "#4b5563",
    "light": "#e5e7eb",
    "blue": "#2f6f9f",
    "cyan": "#48a9a6",
    "green": "#4c956c",
    "gold": "#d99a2b",
    "red": "#c44536",
    "purple": "#7b5ea7",
    "ink": "#111827",
}

REGIME_COLORS = {
    "flexure-dominated proxy": "#2f6f9f",
    "shear-critical proxy": "#c44536",
    "axial-risk proxy": "#d99a2b",
    "mixed-boundary proxy": "#7b5ea7",
}


def sample_count(df: pd.DataFrame) -> pd.Series:
    for col in ["n_x", "n", "n_y"]:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").fillna(1)
    return pd.Series(np.ones(df.shape[0]), index=df.index)


def _num(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    numeric = [
        "ductility_estimate",
        "B_mm",
        "H_mm",
        "D_eq_mm",
        "L_mm",
        "fc_MPa",
        "fy_long_MPa",
        "rho_long",
        "rho_trans",
        "axial_load_kN",
        "P_over_D",
        "L_over_h",
        "aspect_BH",
    ]
    df = _num(df, numeric)

    area = df["B_mm"] * df["H_mm"]
    denom = area * df["fc_MPa"]
    with np.errstate(divide="ignore", invalid="ignore"):
        df["phys_axial_ratio"] = (df["axial_load_kN"] * 1000.0) / denom

    df["phys_shear_span"] = df["L_over_h"]
    missing_span = df["phys_shear_span"].isna()
    if missing_span.any():
        df.loc[missing_span, "phys_shear_span"] = (
            df.loc[missing_span, "L_mm"] / df.loc[missing_span, "H_mm"]
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        df["phys_confinement"] = (
            df["rho_trans"] * df["fy_long_MPa"] / df["fc_MPa"]
        )

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df = df.dropna(subset=["source_group", "ductility_estimate"]).copy()
    return df


def campaign_atlas(df: pd.DataFrame) -> pd.DataFrame:
    descriptors = [
        "phys_shear_span",
        "phys_axial_ratio",
        "phys_confinement",
        "rho_long",
        "rho_trans",
        "fc_MPa",
        "fy_long_MPa",
        "aspect_BH",
        "B_mm",
        "H_mm",
    ]
    agg = df.groupby("source_group").agg(
        n=("ductility_estimate", "size"),
        ductility_mean=("ductility_estimate", "mean"),
        ductility_sd=("ductility_estimate", "std"),
        **{f"{col}_mean": (col, "mean") for col in descriptors},
        **{f"{col}_sd": (col, "std") for col in descriptors},
    )
    return agg.reset_index()


def _convex_hull(points: np.ndarray) -> np.ndarray:
    pts = sorted(set(map(tuple, points)))
    if len(pts) <= 1:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def _point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    if len(polygon) < 3:
        return False
    x, y = point
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = (yi > y) != (yj > y) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def compute_mechanical_domain_distance(atlas: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    feature_cols = [
        "phys_shear_span_mean",
        "phys_axial_ratio_mean",
        "phys_confinement_mean",
        "rho_long_mean",
        "rho_trans_mean",
        "fc_MPa_mean",
        "fy_long_MPa_mean",
        "aspect_BH_mean",
        "B_mm_mean",
        "H_mm_mean",
    ]
    work = atlas[["source_group", "n"] + feature_cols].copy()
    work[feature_cols] = work[feature_cols].apply(pd.to_numeric, errors="coerce")
    imputer = SimpleImputer(strategy="median")
    X_raw = imputer.fit_transform(work[feature_cols])
    scaler_all = StandardScaler()
    X_all = scaler_all.fit_transform(X_raw)
    pca = PCA(n_components=2, random_state=RNG_SEED)
    coords = pca.fit_transform(X_all)

    rows = []
    groups = work["source_group"].to_numpy()
    for idx, group in enumerate(groups):
        train_idx = np.array([i for i in range(len(groups)) if i != idx])
        train_raw = X_raw[train_idx]
        hold_raw = X_raw[[idx]]

        scaler = StandardScaler().fit(train_raw)
        train = scaler.transform(train_raw)
        hold = scaler.transform(hold_raw)[0]

        centroid = train.mean(axis=0)
        diff = hold - centroid
        centroid_distance = float(np.linalg.norm(diff))
        nearest_distance = float(np.min(np.linalg.norm(train - hold, axis=1)))

        try:
            lw = LedoitWolf().fit(train)
            mahal = float(math.sqrt(max(diff @ lw.precision_ @ diff, 0.0)))
        except Exception:
            cov = np.cov(train, rowvar=False)
            cov = cov + np.eye(cov.shape[0]) * 1e-6
            inv = np.linalg.pinv(cov)
            mahal = float(math.sqrt(max(diff @ inv @ diff, 0.0)))

        hull = _convex_hull(coords[train_idx])
        outside_hull = not _point_in_polygon(coords[idx], hull)

        rows.append(
            {
                "source_group": group,
                "n": int(work.loc[idx, "n"]),
                "pca1": float(coords[idx, 0]),
                "pca2": float(coords[idx, 1]),
                "pca_var1": float(pca.explained_variance_ratio_[0]),
                "pca_var2": float(pca.explained_variance_ratio_[1]),
                "centroid_distance": centroid_distance,
                "nearest_source_distance": nearest_distance,
                "shrinkage_mahalanobis_distance": mahal,
                "outside_training_hull": bool(outside_hull),
            }
        )

    out = pd.DataFrame(rows)
    for col in [
        "centroid_distance",
        "nearest_source_distance",
        "shrinkage_mahalanobis_distance",
    ]:
        lo, hi = out[col].min(), out[col].max()
        out[f"{col}_scaled"] = (out[col] - lo) / (hi - lo + 1e-12)
    out["transfer_risk_index"] = (
        out["centroid_distance_scaled"]
        + out["nearest_source_distance_scaled"]
        + out["shrinkage_mahalanobis_distance_scaled"]
        + out["outside_training_hull"].astype(float)
    ) / 4.0
    return out, feature_cols


def merge_logo_metrics(distance: pd.DataFrame) -> pd.DataFrame:
    logo = pd.read_csv(LOGO_FILE)
    logo = _num(
        logo,
        ["n", "R2", "RMSE", "MAE", "bias", "observed_mean", "predicted_mean"],
    )
    focus = logo[logo["model"] == FOCUS_MODEL].copy()
    focus["abs_bias"] = focus["bias"].abs()
    merged = distance.merge(
        focus,
        left_on="source_group",
        right_on="held_out_campaign",
        how="left",
    )
    return merged


def rank_corr_with_permutation(
    x: np.ndarray, y: np.ndarray, n_perm: int = 5000, seed: int = RNG_SEED
) -> tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 4 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return np.nan, np.nan
    xr = pd.Series(x).rank(method="average").to_numpy()
    yr = pd.Series(y).rank(method="average").to_numpy()
    obs = float(np.corrcoef(xr, yr)[0, 1])
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        yp = rng.permutation(yr)
        stat = float(np.corrcoef(xr, yp)[0, 1])
        if abs(stat) >= abs(obs):
            count += 1
    pval = (count + 1.0) / (n_perm + 1.0)
    return obs, pval


def compute_correlations(merged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    distance_cols = [
        "centroid_distance",
        "nearest_source_distance",
        "shrinkage_mahalanobis_distance",
        "transfer_risk_index",
    ]
    error_cols = ["MAE", "RMSE", "abs_bias", "R2"]
    for dcol, ecol in itertools.product(distance_cols, error_cols):
        rho, pval = rank_corr_with_permutation(
            merged[dcol].to_numpy(dtype=float),
            merged[ecol].to_numpy(dtype=float),
        )
        rows.append(
            {
                "distance_metric": dcol,
                "transfer_metric": ecol,
                "spearman_rho": rho,
                "permutation_p_two_sided": pval,
                "n_campaigns": int(merged[[dcol, ecol]].dropna().shape[0]),
            }
        )
    return pd.DataFrame(rows)


def assign_regimes(atlas: pd.DataFrame) -> pd.DataFrame:
    out = atlas.copy()
    shear = out["phys_shear_span_mean"].astype(float)
    axial = out["phys_axial_ratio_mean"].astype(float)
    conf = out["phys_confinement_mean"].astype(float)
    shear_low = shear.quantile(1 / 3)
    shear_high = shear.quantile(2 / 3)
    axial_high = axial.quantile(2 / 3)
    conf_high = conf.quantile(2 / 3)

    regimes = []
    for _, row in out.iterrows():
        if row["phys_axial_ratio_mean"] >= axial_high:
            regimes.append("axial-risk proxy")
        elif row["phys_shear_span_mean"] <= shear_low and row["phys_confinement_mean"] <= conf_high:
            regimes.append("shear-critical proxy")
        elif row["phys_shear_span_mean"] >= shear_high and row["phys_axial_ratio_mean"] < axial_high:
            regimes.append("flexure-dominated proxy")
        else:
            regimes.append("mixed-boundary proxy")
    out["mechanical_regime_proxy"] = regimes
    out["regime_rule"] = (
        "Campaign-level proxy from terciles of shear span, axial-load ratio, "
        "and confinement proxy; not an observed failure-mode label."
    )
    return out


def summarize_regime_transfer(regime: pd.DataFrame, merged: pd.DataFrame) -> pd.DataFrame:
    joined = merged.merge(
        regime[["source_group", "mechanical_regime_proxy"]],
        on="source_group",
        how="left",
    )
    rows = []
    for reg, sub in joined.groupby("mechanical_regime_proxy", dropna=False):
        rows.append(
            {
                "mechanical_regime_proxy": reg,
                "n_campaigns": int(sub["source_group"].nunique()),
                "n_specimens": int(sub["n_x"].sum() if "n_x" in sub else sub["n"].sum()),
                "mean_LOGO_R2": float(sub["R2"].mean()),
                "median_LOGO_R2": float(sub["R2"].median()),
                "mean_LOGO_MAE": float(sub["MAE"].mean()),
                "median_LOGO_MAE": float(sub["MAE"].median()),
                "mean_abs_bias": float(sub["abs_bias"].mean()),
                "median_transfer_risk_index": float(sub["transfer_risk_index"].median()),
            }
        )
    return pd.DataFrame(rows).sort_values("median_LOGO_MAE", ascending=False)


def feature_columns_for_model(df: pd.DataFrame) -> list[str]:
    cols = [
        "B_mm",
        "H_mm",
        "D_eq_mm",
        "L_mm",
        "fc_MPa",
        "fy_long_MPa",
        "rho_long",
        "rho_trans",
        "axial_load_kN",
        "P_over_D",
        "L_over_h",
        "aspect_BH",
        "phys_axial_ratio",
        "phys_shear_span",
        "phys_confinement",
    ]
    return [c for c in cols if c in df.columns]


@dataclass
class SelectionResult:
    k: int
    strategy: str
    draw: int
    r2: float
    mae: float
    dummy_r2: float
    dummy_mae: float
    coverage_mean_nn_distance: float
    coverage_max_nn_distance: float
    selected_campaigns: str
    n_train: int
    n_test: int


def coverage_scores(selected: list[str], campaign_space: pd.DataFrame) -> tuple[float, float]:
    selected = list(selected)
    unselected = [g for g in campaign_space.index if g not in selected]
    if not unselected:
        return np.nan, np.nan
    S = campaign_space.loc[selected].to_numpy(dtype=float)
    U = campaign_space.loc[unselected].to_numpy(dtype=float)
    dist = np.sqrt(((U[:, None, :] - S[None, :, :]) ** 2).sum(axis=2))
    nn = dist.min(axis=1)
    return float(nn.mean()), float(nn.max())


def evaluate_selection(
    df: pd.DataFrame,
    feature_cols: list[str],
    selected: list[str],
    campaign_space: pd.DataFrame,
    k: int,
    strategy: str,
    draw: int,
) -> SelectionResult:
    train_mask = df["source_group"].isin(selected)
    test_mask = ~train_mask
    train = df[train_mask].copy()
    test = df[test_mask].copy()
    X_train = train[feature_cols]
    y_train = train["ductility_estimate"].to_numpy(dtype=float)
    X_test = test[feature_cols]
    y_test = test["ductility_estimate"].to_numpy(dtype=float)

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Lasso(alpha=1.0, max_iter=50000, random_state=RNG_SEED),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train, y_train)
    pred = model.predict(X_test)
    dummy = np.repeat(np.nanmean(y_train), len(y_test))

    mean_cov, max_cov = coverage_scores(selected, campaign_space)
    return SelectionResult(
        k=k,
        strategy=strategy,
        draw=draw,
        r2=float(r2_score(y_test, pred)),
        mae=float(mean_absolute_error(y_test, pred)),
        dummy_r2=float(r2_score(y_test, dummy)),
        dummy_mae=float(mean_absolute_error(y_test, dummy)),
        coverage_mean_nn_distance=mean_cov,
        coverage_max_nn_distance=max_cov,
        selected_campaigns=";".join(selected),
        n_train=int(train.shape[0]),
        n_test=int(test.shape[0]),
    )


def select_maxmin(
    campaign_space: pd.DataFrame, k: int, start: str | None = None
) -> list[str]:
    groups = list(campaign_space.index)
    X = campaign_space.to_numpy(dtype=float)
    if start is None:
        centroid = X.mean(axis=0)
        start_idx = int(np.argmin(np.linalg.norm(X - centroid, axis=1)))
        selected = [groups[start_idx]]
    else:
        selected = [start]
    while len(selected) < k:
        remaining = [g for g in groups if g not in selected]
        S = campaign_space.loc[selected].to_numpy(dtype=float)
        best_g, best_d = None, -np.inf
        for g in remaining:
            x = campaign_space.loc[[g]].to_numpy(dtype=float)
            d = np.sqrt(((x - S) ** 2).sum(axis=1)).min()
            if d > best_d:
                best_d = d
                best_g = g
        selected.append(best_g)
    return selected


def select_regime_stratified(
    groups_by_regime: dict[str, list[str]],
    all_groups: list[str],
    campaign_space: pd.DataFrame,
    k: int,
    rng: np.random.Generator,
) -> list[str]:
    regimes = [r for r, gs in groups_by_regime.items() if gs]
    rng.shuffle(regimes)
    selected: list[str] = []
    for reg in regimes:
        if len(selected) >= k:
            break
        candidates = [g for g in groups_by_regime[reg] if g not in selected]
        if candidates:
            selected.append(str(rng.choice(candidates)))
    while len(selected) < k:
        remaining = [g for g in all_groups if g not in selected]
        if not selected:
            selected.append(str(rng.choice(remaining)))
        else:
            S = campaign_space.loc[selected].to_numpy(dtype=float)
            distances = []
            for g in remaining:
                x = campaign_space.loc[[g]].to_numpy(dtype=float)
                d = np.sqrt(((x - S) ** 2).sum(axis=1)).min()
                distances.append((d, g))
            max_d = max(d for d, _ in distances)
            ties = [g for d, g in distances if abs(d - max_d) < 1e-12]
            selected.append(str(rng.choice(ties)))
    return selected


def run_coverage_selection(
    df: pd.DataFrame,
    atlas: pd.DataFrame,
    regime: pd.DataFrame,
    feature_cols: list[str],
    domain_features: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    campaign_matrix = atlas.set_index("source_group")[domain_features].copy()
    campaign_matrix = campaign_matrix.apply(pd.to_numeric, errors="coerce")
    X_campaign = SimpleImputer(strategy="median").fit_transform(campaign_matrix)
    X_campaign = StandardScaler().fit_transform(X_campaign)
    campaign_space = pd.DataFrame(
        X_campaign,
        index=campaign_matrix.index,
        columns=[f"z{i+1}" for i in range(X_campaign.shape[1])],
    )

    rng = np.random.default_rng(RNG_SEED)
    all_groups = list(campaign_space.index)
    groups_by_regime = (
        regime.groupby("mechanical_regime_proxy")["source_group"].apply(list).to_dict()
    )
    ks = [4, 6, 8, 10, 12, 14]
    results: list[SelectionResult] = []

    for k in ks:
        random_seen = set()
        for draw in range(100):
            selected = list(rng.choice(all_groups, size=k, replace=False))
            key = tuple(sorted(selected))
            if key in random_seen:
                continue
            random_seen.add(key)
            results.append(
                evaluate_selection(
                    df, feature_cols, selected, campaign_space, k, "random", draw
                )
            )

        for draw in range(100):
            selected = select_regime_stratified(
                groups_by_regime, all_groups, campaign_space, k, rng
            )
            results.append(
                evaluate_selection(
                    df,
                    feature_cols,
                    selected,
                    campaign_space,
                    k,
                    "regime_stratified_coverage",
                    draw,
                )
            )

        for draw, start in enumerate(all_groups):
            selected = select_maxmin(campaign_space, k, start=start)
            results.append(
                evaluate_selection(
                    df,
                    feature_cols,
                    selected,
                    campaign_space,
                    k,
                    "maxmin_mechanical_coverage",
                    draw,
                )
            )

    raw = pd.DataFrame([r.__dict__ for r in results])
    summary = (
        raw.groupby(["k", "strategy"], as_index=False)
        .agg(
            n_draws=("draw", "count"),
            median_R2=("r2", "median"),
            q05_R2=("r2", lambda x: float(np.quantile(x, 0.05))),
            q95_R2=("r2", lambda x: float(np.quantile(x, 0.95))),
            median_MAE=("mae", "median"),
            q05_MAE=("mae", lambda x: float(np.quantile(x, 0.05))),
            q95_MAE=("mae", lambda x: float(np.quantile(x, 0.95))),
            median_delta_R2_vs_dummy=(
                "r2",
                "median",
            ),
            median_coverage_mean_nn_distance=("coverage_mean_nn_distance", "median"),
            median_coverage_max_nn_distance=("coverage_max_nn_distance", "median"),
            median_n_train=("n_train", "median"),
            median_n_test=("n_test", "median"),
        )
        .sort_values(["k", "strategy"])
    )
    # Compute delta from dummy after groupby to avoid opaque custom lambdas.
    delta = raw.assign(delta_R2_vs_dummy=raw["r2"] - raw["dummy_r2"]).groupby(
        ["k", "strategy"], as_index=False
    )["delta_R2_vs_dummy"].median()
    summary = summary.drop(columns=["median_delta_R2_vs_dummy"]).merge(
        delta.rename(columns={"delta_R2_vs_dummy": "median_delta_R2_vs_dummy"}),
        on=["k", "strategy"],
        how="left",
    )
    return raw, summary


def make_literature_validation_matrix() -> pd.DataFrame:
    rows = [
        {
            "evidence_family": "RC-column cyclic-test databases and PEER structural performance data",
            "typical_validation_unit": "Specimen or pooled record",
            "source_domain_treatment": "Campaign/source provenance is often available but not always used as validation unit.",
            "direct_role_in_this_paper": "Defines the experimental source-domain unit and specimen provenance.",
            "bounded_takeaway": "Database size alone is not sufficient; source provenance controls transfer claims.",
        },
        {
            "evidence_family": "Classical RC-column drift or deformation-capacity equations",
            "typical_validation_unit": "Original calibration set and input-definition domain",
            "source_domain_treatment": "Calibration-domain boundaries are equation-specific.",
            "direct_role_in_this_paper": "Used only as supplementary out-of-domain stress-test context.",
            "bounded_takeaway": "Equation comparisons must respect input definitions and calibration domain.",
        },
        {
            "evidence_family": "Recent RC/structural-component machine-learning ductility studies",
            "typical_validation_unit": "Frequently random specimen split; some use cross-validation.",
            "source_domain_treatment": "Campaign-disjoint transfer is rarely the main validation target.",
            "direct_role_in_this_paper": "Motivates source-aware LOGO validation and transfer-risk mapping.",
            "bounded_takeaway": "High random-split accuracy does not establish cross-campaign deployment reliability.",
        },
        {
            "evidence_family": "Uncertainty-aware and conformal prediction workflows",
            "typical_validation_unit": "Held-out residual distribution or exchangeability unit",
            "source_domain_treatment": "Exchangeability can fail when campaigns are mechanically structured.",
            "direct_role_in_this_paper": "Supports cautious intervals and false-safe filters as decision diagnostics.",
            "bounded_takeaway": "Intervals should be interpreted with source-domain caveats.",
        },
        {
            "evidence_family": "Performance-based earthquake engineering component modelling",
            "typical_validation_unit": "Mechanism, component class, and ground-motion or loading context",
            "source_domain_treatment": "Physical regime and boundary-condition coverage are central.",
            "direct_role_in_this_paper": "Frames ML ductility modelling as a transfer problem in seismic component evidence.",
            "bounded_takeaway": "Transfer claims require mechanical-regime coverage, not only algorithm comparison.",
        },
    ]
    return pd.DataFrame(rows)


def make_formula_domain_audit() -> pd.DataFrame:
    rows = [
        {
            "formula_family": "Panagiotakos-Fardis deformation-capacity equations",
            "required_before_primary_comparison": "Extract original calibration range, member type, loading protocol, drift/ductility definition, and input-variable definitions from the source paper.",
            "current_R08_status": "Not used as primary evidence; retained only as supplementary stress-test context.",
            "risk_if_left_in_main_text": "A negative score can be misread as failure of the original equation rather than domain/input mismatch.",
            "R08_action": "Keep in Supplementary Information and state calibration-domain matching is unresolved.",
        },
        {
            "formula_family": "Elwood-Moehle shear/flexure-shear capacity family",
            "required_before_primary_comparison": "Extract original failure-mode assumptions, axial-load range, shear-span range, transverse-reinforcement definitions, and target response variable.",
            "current_R08_status": "Not used as primary evidence; retained only as supplementary stress-test context.",
            "risk_if_left_in_main_text": "The paper could appear to compare unlike response definitions.",
            "R08_action": "Keep in Supplementary Information and avoid ranking against ML learners in the main results.",
        },
        {
            "formula_family": "Haselton component-capacity / collapse-related equation family",
            "required_before_primary_comparison": "Extract original calibration database, backbone parameter definitions, member class, and response metric alignment.",
            "current_R08_status": "Not used as primary evidence; retained only as supplementary stress-test context.",
            "risk_if_left_in_main_text": "A severe extrapolation may be mistaken for a coding or theoretical error.",
            "R08_action": "Keep in Supplementary Information with an explicit domain-audit note.",
        },
    ]
    return pd.DataFrame(rows)


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(FIG_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=600)
    plt.close(fig)


def plot_domain_distance(merged: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(8.2, 5.1))
    gs = gridspec.GridSpec(
        2, 3, figure=fig, width_ratios=[1.45, 1.0, 1.0], height_ratios=[1, 1]
    )
    ax0 = fig.add_subplot(gs[:, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[1, 1:])
    n_size = sample_count(merged)

    sc = ax0.scatter(
        merged["pca1"],
        merged["pca2"],
        c=merged["MAE"],
        s=35 + 3.5 * n_size.astype(float),
        cmap="viridis",
        edgecolor="white",
        linewidth=0.7,
    )
    for _, row in merged.iterrows():
        ax0.text(row["pca1"], row["pca2"], str(row["source_group"]).replace("_", "\n"), fontsize=5.8)
    ax0.axhline(0, color=PALETTE["light"], lw=0.7)
    ax0.axvline(0, color=PALETTE["light"], lw=0.7)
    ax0.set_xlabel(f"Mechanical PCA 1 ({merged['pca_var1'].iloc[0]*100:.1f}% var.)")
    ax0.set_ylabel(f"Mechanical PCA 2 ({merged['pca_var2'].iloc[0]*100:.1f}% var.)")
    ax0.set_title("A  Unequal mechanical source domains", loc="left", fontweight="bold")
    cbar = fig.colorbar(sc, ax=ax0, fraction=0.046, pad=0.02)
    cbar.set_label("LOGO MAE")

    for ax, dcol, title in [
        (ax1, "nearest_source_distance", "B  Nearest source"),
        (ax2, "shrinkage_mahalanobis_distance", "C  Mahalanobis"),
    ]:
        ax.scatter(merged[dcol], merged["MAE"], color=PALETTE["blue"], s=28, alpha=0.88)
        z = merged[[dcol, "MAE"]].dropna()
        if z.shape[0] >= 4:
            coef = np.polyfit(z[dcol], z["MAE"], 1)
            xx = np.linspace(z[dcol].min(), z[dcol].max(), 50)
            ax.plot(xx, coef[0] * xx + coef[1], color=PALETTE["red"], lw=1.2)
        rho, pval = rank_corr_with_permutation(
            merged[dcol].to_numpy(float), merged["MAE"].to_numpy(float), n_perm=3000
        )
        ax.text(
            0.02,
            0.96,
            f"Spearman rho={rho:.2f}\nperm. p={pval:.3f}",
            transform=ax.transAxes,
            va="top",
            fontsize=6.5,
        )
        ax.set_xlabel(dcol.replace("_", " ").replace("shrinkage ", ""))
        ax.set_ylabel("LOGO MAE")
        ax.set_title(title, loc="left", fontweight="bold")

    top = merged.sort_values("transfer_risk_index", ascending=False).head(8)
    y = np.arange(top.shape[0])
    ax3.barh(y, top["transfer_risk_index"], color=PALETTE["gold"], height=0.6, label="Transfer-risk index")
    ax3.scatter(top["MAE"] / max(top["MAE"].max(), 1e-12), y, color=PALETTE["red"], s=35, label="MAE scaled")
    ax3.set_yticks(y)
    ax3.set_yticklabels(top["source_group"])
    ax3.invert_yaxis()
    ax3.set_xlabel("Scaled value")
    ax3.set_title("D  Ranked transfer-risk domains", loc="left", fontweight="bold")
    ax3.legend(loc="lower right")

    fig.suptitle(
        "Mechanical-domain distance converts campaign provenance into transfer-risk evidence",
        x=0.02,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.12, wspace=0.52, hspace=0.58)
    save_fig(fig, "R08_mechanical_domain_distance_transfer_risk")


def plot_regime_proxy(merged: pd.DataFrame, regime: pd.DataFrame) -> None:
    joined = merged.merge(
        regime[["source_group", "mechanical_regime_proxy"]], on="source_group", how="left"
    )
    fig = plt.figure(figsize=(7.8, 5.1))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.0], height_ratios=[1, 1])
    ax0 = fig.add_subplot(gs[:, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 1])
    n_size = sample_count(joined)

    for reg, sub in joined.groupby("mechanical_regime_proxy"):
        sub_n = sample_count(sub)
        ax0.scatter(
            sub["pca1"],
            sub["pca2"],
            s=35 + 3.5 * sub_n.astype(float),
            color=REGIME_COLORS.get(reg, PALETTE["neutral"]),
            edgecolor="white",
            linewidth=0.7,
            label=reg,
            alpha=0.9,
        )
        for _, row in sub.iterrows():
            ax0.text(row["pca1"], row["pca2"], str(row["source_group"]).replace("_", "\n"), fontsize=5.8)
    ax0.axhline(0, color=PALETTE["light"], lw=0.7)
    ax0.axvline(0, color=PALETTE["light"], lw=0.7)
    ax0.set_xlabel("Mechanical PCA 1")
    ax0.set_ylabel("Mechanical PCA 2")
    ax0.set_title("A  Regime proxies map error back to mechanics", loc="left", fontweight="bold")
    ax0.legend(loc="best", fontsize=6)

    order = (
        joined.groupby("mechanical_regime_proxy")["MAE"].median().sort_values(ascending=False).index.tolist()
    )
    data = [joined.loc[joined["mechanical_regime_proxy"] == reg, "MAE"].dropna().to_numpy() for reg in order]
    bp = ax1.boxplot(data, patch_artist=True, showfliers=False)
    for patch, reg in zip(bp["boxes"], order):
        patch.set_facecolor(REGIME_COLORS.get(reg, PALETTE["neutral"]))
        patch.set_alpha(0.25)
        patch.set_edgecolor(REGIME_COLORS.get(reg, PALETTE["neutral"]))
    for i, reg in enumerate(order, start=1):
        vals = joined.loc[joined["mechanical_regime_proxy"] == reg, "MAE"].dropna().to_numpy()
        jitter = np.linspace(-0.08, 0.08, len(vals)) if len(vals) else []
        ax1.scatter(np.full(len(vals), i) + jitter, vals, s=24, color=REGIME_COLORS.get(reg, PALETTE["neutral"]), alpha=0.9)
    ax1.set_xticks(range(1, len(order) + 1))
    short = {
        "flexure-dominated proxy": "flexure",
        "mixed-boundary proxy": "mixed",
        "shear-critical proxy": "shear",
        "axial-risk proxy": "axial",
    }
    ax1.set_xticklabels([short.get(o, o) for o in order], fontsize=6.5)
    ax1.set_ylabel("LOGO MAE")
    ax1.set_title("B  Transfer error differs across regime proxies", loc="left", fontweight="bold")

    heat_cols = [
        "phys_shear_span_mean",
        "phys_axial_ratio_mean",
        "phys_confinement_mean",
    ]
    heat = joined.set_index("source_group")[heat_cols].copy()
    heat = heat.apply(pd.to_numeric, errors="coerce")
    heat = (heat - heat.mean()) / heat.std(ddof=0)
    heat = heat.loc[joined.sort_values(["mechanical_regime_proxy", "MAE"])["source_group"]]
    im = ax2.imshow(heat.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
    ax2.set_yticks(np.arange(heat.shape[0]))
    ax2.set_yticklabels(heat.index, fontsize=5.4)
    ax2.set_xticks(np.arange(len(heat_cols)))
    ax2.set_xticklabels(["shear span", "axial load", "confinement"], fontsize=6)
    ax2.set_title("C  Mechanical descriptor map", loc="left", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.02)
    cbar.set_label("z score")

    fig.suptitle(
        "Failure-regime proxies bound interpretation without inventing observed failure modes",
        x=0.02,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.08, right=0.97, top=0.86, bottom=0.12, wspace=0.34, hspace=0.70)
    save_fig(fig, "R08_failure_regime_proxy_transfer")


def plot_coverage_selection(raw: pd.DataFrame, summary: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(7.8, 5.0))
    gs = gridspec.GridSpec(2, 2, figure=fig)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])

    colors = {
        "random": PALETTE["neutral"],
        "regime_stratified_coverage": PALETTE["green"],
        "maxmin_mechanical_coverage": PALETTE["blue"],
    }
    labels = {
        "random": "Random sources",
        "regime_stratified_coverage": "Regime-stratified coverage",
        "maxmin_mechanical_coverage": "Max-min mechanical coverage",
    }
    for strategy, sub in summary.groupby("strategy"):
        sub = sub.sort_values("k")
        color = colors.get(strategy, PALETTE["neutral"])
        ax0.plot(sub["k"], sub["median_R2"], marker="o", color=color, lw=1.4, label=labels.get(strategy, strategy))
        ax0.fill_between(
            sub["k"],
            np.clip(sub["q05_R2"], -2.0, 0.5),
            np.clip(sub["q95_R2"], -2.0, 0.5),
            color=color,
            alpha=0.12,
            linewidth=0,
        )
        ax1.plot(sub["k"], sub["median_MAE"], marker="o", color=color, lw=1.4)
        ax1.fill_between(
            sub["k"],
            np.clip(sub["q05_MAE"], 0, 6.0),
            np.clip(sub["q95_MAE"], 0, 6.0),
            color=color,
            alpha=0.12,
            linewidth=0,
        )
        ax2.plot(sub["k"], sub["median_coverage_max_nn_distance"], marker="o", color=color, lw=1.4)

    ax0.axhline(0, color=PALETTE["light"], lw=0.8)
    ax0.set_ylim(-2.0, 0.5)
    ax0.text(0.02, 0.94, "Axis clipped at R2=-2; full values in source data.", transform=ax0.transAxes, fontsize=6.3, va="top")
    ax0.set_title("A  Coverage-aware source choice changes transfer R2", loc="left", fontweight="bold")
    ax0.set_xlabel("Number of source campaigns used for training")
    ax0.set_ylabel("Held-out campaign R2")
    ax0.legend(loc="lower right", fontsize=6)

    ax1.set_title("B  MAE response to source diversity", loc="left", fontweight="bold")
    ax1.set_ylim(1.0, 6.0)
    ax1.set_xlabel("Number of source campaigns used for training")
    ax1.set_ylabel("Held-out campaign MAE")

    ax2.set_title("C  Mechanical coverage gap shrinks with selected sources", loc="left", fontweight="bold")
    ax2.set_xlabel("Number of source campaigns used for training")
    ax2.set_ylabel("Max nearest distance to selected sources")

    for strategy, sub in raw.groupby("strategy"):
        y_plot = np.clip(sub["r2"], -2.0, 0.5)
        ax3.scatter(
            sub["coverage_max_nn_distance"],
            y_plot,
            s=11,
            color=colors.get(strategy, PALETTE["neutral"]),
            alpha=0.28 if strategy == "random" else 0.45,
            label=labels.get(strategy, strategy),
        )
    rho, pval = rank_corr_with_permutation(
        raw["coverage_max_nn_distance"].to_numpy(float), raw["r2"].to_numpy(float), n_perm=3000
    )
    p_text = "p<0.001" if pval < 0.001 else f"p={pval:.3f}"
    ax3.text(
        0.04,
        0.05,
        f"Spearman rho={rho:.2f}\nperm. {p_text}",
        transform=ax3.transAxes,
        fontsize=6.5,
        va="bottom",
    )
    ax3.axhline(0, color=PALETTE["light"], lw=0.8)
    ax3.set_ylim(-2.0, 0.5)
    ax3.text(0.04, 0.18, "Values below -2 are clipped.", transform=ax3.transAxes, fontsize=6.3, va="bottom")
    ax3.set_xlabel("Coverage gap: max nearest distance")
    ax3.set_ylabel("Held-out campaign R2")
    ax3.set_title("D  Coverage gap is a transfer-risk diagnostic", loc="left", fontweight="bold")

    fig.suptitle(
        "Source diversity should be designed for mechanical coverage, not counted as raw n",
        x=0.02,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.86, bottom=0.12, wspace=0.32, hspace=0.48)
    save_fig(fig, "R08_coverage_aware_source_selection")


def write_outputs() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    df = load_dataset()
    logo = pd.read_csv(LOGO_FILE)
    focus_groups = sorted(
        logo.loc[logo["model"] == FOCUS_MODEL, "held_out_campaign"].dropna().unique()
    )
    extension_pool = df.loc[~df["source_group"].isin(focus_groups)].copy()
    if not extension_pool.empty:
        extension_audit = (
            extension_pool.groupby("source_group", as_index=False)
            .agg(
                n_candidate_specimens=("ductility_estimate", "size"),
                ductility_mean=("ductility_estimate", "mean"),
                note=("source_group", lambda _: "Candidate extension only; not included in R05/R08 primary LOGO evidence."),
            )
            .sort_values("source_group")
        )
    else:
        extension_audit = pd.DataFrame(
            columns=["source_group", "n_candidate_specimens", "ductility_mean", "note"]
        )
    df = df.loc[df["source_group"].isin(focus_groups)].copy()

    atlas = campaign_atlas(df)
    distance, domain_features = compute_mechanical_domain_distance(atlas)
    merged = merge_logo_metrics(distance)
    correlations = compute_correlations(merged)
    regime = assign_regimes(atlas)
    regime_summary = summarize_regime_transfer(regime, merged)
    feature_cols = feature_columns_for_model(df)
    raw_selection, selection_summary = run_coverage_selection(
        df, atlas, regime, feature_cols, domain_features
    )
    literature_matrix = make_literature_validation_matrix()
    formula_audit = make_formula_domain_audit()

    extension_audit.to_csv(OUT_DIR / "r08_candidate_extension_pool_audit.csv", index=False)
    atlas.to_csv(OUT_DIR / "r08_campaign_mechanical_atlas.csv", index=False)
    merged.to_csv(OUT_DIR / "r08_mechanical_domain_distance.csv", index=False)
    correlations.to_csv(OUT_DIR / "r08_distance_error_correlations.csv", index=False)
    regime.to_csv(OUT_DIR / "r08_mechanical_regime_proxy_by_campaign.csv", index=False)
    regime_summary.to_csv(OUT_DIR / "r08_regime_proxy_transfer_summary.csv", index=False)
    raw_selection.to_csv(OUT_DIR / "r08_coverage_source_selection_raw.csv", index=False)
    selection_summary.to_csv(OUT_DIR / "r08_coverage_source_selection_summary.csv", index=False)
    literature_matrix.to_csv(OUT_DIR / "r08_validation_unit_literature_matrix.csv", index=False)
    formula_audit.to_csv(OUT_DIR / "r08_formula_domain_audit.csv", index=False)

    plot_domain_distance(merged)
    plot_regime_proxy(merged, regime)
    plot_coverage_selection(raw_selection, selection_summary)

    print("R08 EESD transfer-risk increment completed.")
    print(f"Campaigns: {atlas.shape[0]}, specimens: {df.shape[0]}")
    print(f"Focus model: {FOCUS_MODEL}")
    print("Key outputs:")
    for name in [
        "r08_mechanical_domain_distance.csv",
        "r08_distance_error_correlations.csv",
        "r08_regime_proxy_transfer_summary.csv",
        "r08_coverage_source_selection_summary.csv",
    ]:
        print(f"  - {OUT_DIR / name}")


if __name__ == "__main__":
    write_outputs()
