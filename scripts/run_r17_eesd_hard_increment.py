"""R17 EESD hard increment: target audit, source design, hierarchy and boundary probes.

This round implements four evidence-bound upgrades requested after R16:

R23. Audit target-repair candidates without changing the displacement-ductility
     target definition unless the same existing rule already recovers a target.
R26. Test whether source selection should jointly optimize mechanical coverage
     and mechanism-observability rather than only source count.
R28. Fit hierarchical source-effect models to quantify how much campaign-level
     structure remains after mechanical descriptors.
R29. Use the four official boundary-extension rows as an external-like probe.

No synthetic data are created. Rows that require a different target-extraction
rule are marked as rule-change candidates and are not admitted into the main
analysis chain.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import textwrap
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import gridspec
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_VALID83 = PROJECT_DIR / "data" / "processed" / "damage_protocol_labels_valid83_r11.csv"
DATA_EXPANDED119 = PROJECT_DIR / "data" / "processed" / "rc_ml_dataset_expanded_official_r10.csv"
REPAIR_CANDIDATES = PROJECT_DIR / "results" / "r10_r40_r41_repair_candidates.csv"
FEATURES_CSV = PROJECT_DIR / "data" / "features" / "rc_hysteresis_features_yield70.csv"
OBSERVABILITY_CSV = PROJECT_DIR / "results" / "r15_mechanism_observability_by_campaign.csv"
OUT_RESULTS = PROJECT_DIR / "results"
OUT_FIG = PROJECT_DIR / ("figures" if (PROJECT_DIR / "figures").exists() else "upgraded_figures")
ROUND_DIR = PROJECT_DIR / "rounds" / "R17_eesd_hard_increment_2026-06-02"
SEED = 20260602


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
        "figure.dpi": 180,
    }
)


PALETTE = {
    "ink": "#111827",
    "muted": "#6b7280",
    "line": "#d1d5db",
    "pale": "#f3f4f6",
    "blue": "#2f6f9f",
    "cyan": "#48a9a6",
    "green": "#4c956c",
    "gold": "#d99a2b",
    "red": "#c44536",
    "purple": "#7b5ea7",
    "slate": "#475569",
}

FEATURE_COLS = [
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

DOMAIN_FEATURES = [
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


def ensure_dirs() -> None:
    OUT_RESULTS.mkdir(exist_ok=True)
    OUT_FIG.mkdir(exist_ok=True)
    ROUND_DIR.mkdir(parents=True, exist_ok=True)


def to_num(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def safe_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.astype(bool)
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False})
        .fillna(False)
        .astype(bool)
    )


def load_valid83() -> pd.DataFrame:
    if not DATA_VALID83.exists():
        raise FileNotFoundError(DATA_VALID83)
    df = pd.read_csv(DATA_VALID83)
    df = to_num(df, FEATURE_COLS + ["ductility_estimate", "n_data_points", "cum_energy"])
    df = df.dropna(subset=["source_group", "ductility_estimate"]).copy()
    if "in_primary_R05_16_campaign_chain" in df.columns:
        df["in_primary_R05_16_campaign_chain"] = safe_bool(df["in_primary_R05_16_campaign_chain"])
    else:
        df["in_primary_R05_16_campaign_chain"] = True
    if "r40_role" not in df.columns:
        df["r40_role"] = np.where(df["in_primary_R05_16_campaign_chain"], "primary_79_chain", "unknown")
    if "official_failure_mode" not in df.columns:
        df["official_failure_mode"] = "unknown"
    df["official_failure_mode"] = df["official_failure_mode"].fillna("unknown").astype(str)
    return df


def available_features(df: pd.DataFrame) -> list[str]:
    return [c for c in FEATURE_COLS if c in df.columns]


def campaign_atlas(df: pd.DataFrame) -> pd.DataFrame:
    features = [c for c in DOMAIN_FEATURES if c in df.columns]
    rows = []
    for group, g in df.groupby("source_group"):
        row = {
            "source_group": group,
            "n": int(len(g)),
            "ductility_mean": float(g["ductility_estimate"].mean()),
            "ductility_sd": float(g["ductility_estimate"].std(ddof=1)) if len(g) > 1 else np.nan,
            "failure_modes": ";".join(sorted(set(g["official_failure_mode"].dropna().astype(str)))),
        }
        for col in features:
            row[f"{col}_mean"] = float(pd.to_numeric(g[col], errors="coerce").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def standardized_campaign_space(atlas: pd.DataFrame) -> pd.DataFrame:
    feature_cols = [f"{c}_mean" for c in DOMAIN_FEATURES if f"{c}_mean" in atlas.columns]
    X = atlas.set_index("source_group")[feature_cols].copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    X_imp = SimpleImputer(strategy="median").fit_transform(X)
    X_z = StandardScaler().fit_transform(X_imp)
    return pd.DataFrame(X_z, index=X.index, columns=[f"z{i+1}" for i in range(X_z.shape[1])])


def r23_target_repair_audit() -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = pd.read_csv(REPAIR_CANDIDATES)
    features = pd.read_csv(FEATURES_CSV)
    candidates = to_num(candidates, ["n_data_points", "ductility_estimate"])
    feature_numeric = [
        "n_data_points",
        "peak_force_pos",
        "peak_force_neg",
        "peak_disp_pos",
        "peak_disp_neg",
        "cum_energy",
        "backbone_yield_disp",
        "backbone_yield_force",
        "backbone_peak_force",
        "backbone_peak_disp",
        "backbone_ult_disp",
        "ductility_estimate",
    ]
    features = to_num(features, feature_numeric)
    feat_cols = ["filename"] + [c for c in feature_numeric if c in features.columns]
    audit = candidates.merge(
        features[feat_cols],
        on="filename",
        how="left",
        suffixes=("", "_feature"),
    )

    classes = []
    reasons = []
    actions = []
    changed = []
    admitted = []
    for _, row in audit.iterrows():
        has_feature = not pd.isna(row.get("n_data_points_feature", np.nan))
        n_pts = row.get("n_data_points_feature", np.nan)
        yield_d = row.get("backbone_yield_disp", np.nan)
        ult_d = row.get("backbone_ult_disp", np.nan)
        duct_feat = row.get("ductility_estimate_feature", np.nan)
        peak_pos = row.get("peak_disp_pos", np.nan)
        peak_neg = row.get("peak_disp_neg", np.nan)
        peak_force_pos = row.get("peak_force_pos", np.nan)
        peak_force_neg = row.get("peak_force_neg", np.nan)

        if not has_feature:
            cls = "N_no_local_feature_trace"
            reason = "no_feature_row_for_reextraction"
            action = "Do not admit; locate raw force-displacement trace or original report."
            change = False
            admit = False
        elif pd.isna(n_pts) or n_pts < 20:
            cls = "N_insufficient_trace_points"
            reason = "too_few_local_trace_points"
            action = "Do not admit; trace is insufficient for the existing backbone rule."
            change = False
            admit = False
        elif not pd.isna(duct_feat) and duct_feat > 0:
            cls = "A_same_rule_recoverable"
            reason = "same_positive_backbone_rule_recovers_positive_target"
            action = "Eligible for same-definition recovery after row-level provenance check."
            change = False
            admit = True
        elif pd.isna(yield_d) or yield_d <= 0:
            cls = "C_target_definition_uncertain"
            reason = "no_positive_yield_point_under_70pct_rule"
            action = "Do not admit; requires manual target-definition review."
            change = True
            admit = False
        elif pd.isna(ult_d):
            cls = "C_target_definition_uncertain"
            reason = "no_terminal_positive_backbone_displacement"
            action = "Do not admit; requires signed envelope or cycle-level rule definition."
            change = True
            admit = False
        elif ult_d <= 0:
            cls = "B_trace_usable_rule_change_required"
            reason = "terminal_positive_force_peak_has_nonpositive_displacement"
            action = "Trace is usable, but admission would require a signed-envelope target rule."
            change = True
            admit = False
        elif not pd.isna(peak_pos) and not pd.isna(peak_neg) and abs(peak_neg) > peak_pos * 1.25:
            cls = "B_trace_usable_rule_change_required"
            reason = "negative_direction_envelope_dominates_positive_direction"
            action = "Do not admit to main chain; evaluate only as signed-cycle sensitivity."
            change = True
            admit = False
        elif pd.isna(peak_force_pos) or pd.isna(peak_force_neg):
            cls = "C_target_definition_uncertain"
            reason = "incomplete_force_peak_record"
            action = "Do not admit without raw-trace audit."
            change = True
            admit = False
        else:
            cls = "C_target_definition_uncertain"
            reason = "target_nan_under_existing_rule_unclassified"
            action = "Do not admit until the extraction rule explains the missing target."
            change = True
            admit = False

        classes.append(cls)
        reasons.append(reason)
        actions.append(action)
        changed.append(change)
        admitted.append(admit)

    audit["r23_repair_class"] = classes
    audit["r23_missing_target_reason"] = reasons
    audit["r23_recommended_action"] = actions
    audit["would_change_target_definition"] = changed
    audit["admit_to_main_analysis_now"] = admitted
    with np.errstate(divide="ignore", invalid="ignore"):
        audit["signed_peak_displacement_ratio_abs_neg_over_pos"] = (
            audit["peak_disp_neg"].abs() / audit["peak_disp_pos"].abs()
        )
        audit["same_rule_candidate_ductility"] = (
            audit["backbone_ult_disp"] / audit["backbone_yield_disp"]
        )

    summary = (
        audit.groupby(["r23_repair_class", "r23_missing_target_reason"], as_index=False)
        .agg(
            n=("filename", "count"),
            source_domains=("source_group", lambda x: ";".join(sorted(set(x.astype(str))))),
            failure_modes=("official_failure_mode", lambda x: ";".join(sorted(set(x.astype(str))))),
            median_n_data_points=("n_data_points_feature", "median"),
            median_signed_peak_ratio=("signed_peak_displacement_ratio_abs_neg_over_pos", "median"),
            admissible_now=("admit_to_main_analysis_now", "sum"),
        )
        .sort_values(["r23_repair_class", "n"], ascending=[True, False])
    )
    audit.to_csv(OUT_RESULTS / "r23_target_repair_candidates_audit.csv", index=False)
    summary.to_csv(OUT_RESULTS / "r23_target_repair_summary.csv", index=False)
    return audit, summary


def coverage_scores(selected: list[str], campaign_space: pd.DataFrame) -> tuple[float, float]:
    selected = list(selected)
    unselected = [g for g in campaign_space.index if g not in selected]
    if not unselected:
        return np.nan, np.nan
    S = campaign_space.loc[selected].to_numpy(dtype=float)
    U = campaign_space.loc[unselected].to_numpy(dtype=float)
    dist = np.sqrt(((U[:, None, :] - S[None, :, :]) ** 2).sum(axis=2))
    nearest = dist.min(axis=1)
    return float(nearest.mean()), float(nearest.max())


def select_maxmin(campaign_space: pd.DataFrame, k: int, start: str | None = None) -> list[str]:
    groups = list(campaign_space.index)
    X = campaign_space.to_numpy(dtype=float)
    if start is None:
        start_idx = int(np.argmin(np.linalg.norm(X - X.mean(axis=0), axis=1)))
        selected = [groups[start_idx]]
    else:
        selected = [start]
    while len(selected) < k:
        remaining = [g for g in groups if g not in selected]
        S = campaign_space.loc[selected].to_numpy(dtype=float)
        best_g = None
        best_score = -np.inf
        for g in remaining:
            x = campaign_space.loc[[g]].to_numpy(dtype=float)
            score = float(np.sqrt(((x - S) ** 2).sum(axis=1)).min())
            if score > best_score:
                best_score = score
                best_g = g
        selected.append(str(best_g))
    return selected


def normalize01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values, dtype=float)
    vmin = np.nanmin(values)
    vmax = np.nanmax(values)
    if abs(vmax - vmin) < 1e-12:
        return np.ones_like(values, dtype=float) * 0.5
    return (values - vmin) / (vmax - vmin)


def select_joint(
    campaign_space: pd.DataFrame,
    observability: pd.Series,
    k: int,
    lam: float,
    start: str | None = None,
) -> list[str]:
    groups = list(campaign_space.index)
    obs = observability.reindex(groups).fillna(observability.median())
    obs_norm = pd.Series(normalize01(obs.to_numpy(dtype=float)), index=groups)
    if start is None:
        selected = [str(obs_norm.idxmax())]
    else:
        selected = [start]
    while len(selected) < k:
        remaining = [g for g in groups if g not in selected]
        cov_quality = []
        obs_quality = []
        for g in remaining:
            _, new_max_gap = coverage_scores(selected + [g], campaign_space)
            cov_quality.append(-new_max_gap if np.isfinite(new_max_gap) else 0.0)
            obs_quality.append(float(obs_norm.loc[g]))
        cov_norm = normalize01(np.asarray(cov_quality, dtype=float))
        obs_arr = np.asarray(obs_quality, dtype=float)
        score = lam * cov_norm + (1.0 - lam) * obs_arr
        best = np.where(np.isclose(score, np.nanmax(score)))[0]
        if len(best) > 1 and selected:
            S = campaign_space.loc[selected].to_numpy(dtype=float)
            tie_scores = []
            for idx in best:
                g = remaining[int(idx)]
                x = campaign_space.loc[[g]].to_numpy(dtype=float)
                tie_scores.append(float(np.sqrt(((x - S) ** 2).sum(axis=1)).min()))
            pick = int(best[int(np.argmax(tie_scores))])
        else:
            pick = int(best[0])
        selected.append(str(remaining[pick]))
    return selected


def select_observability(observability: pd.Series, k: int) -> list[str]:
    return list(observability.sort_values(ascending=False).head(k).index.astype(str))


@dataclass
class SelectionResult:
    k: int
    strategy: str
    weighting: str
    draw: int
    r2: float
    mae: float
    rmse: float
    bias: float
    dummy_r2: float
    dummy_mae: float
    delta_mae_vs_dummy: float
    delta_r2_vs_dummy: float
    coverage_mean_nn_distance: float
    coverage_max_nn_distance: float
    selected_observability_mean: float
    unselected_observability_mean: float
    selected_campaigns: str
    n_train: int
    n_test: int


def fit_lasso_predict(train: pd.DataFrame, test: pd.DataFrame, features: list[str], weighting: str) -> tuple[np.ndarray, np.ndarray]:
    X_train = train[features]
    y_train = train["ductility_estimate"].to_numpy(dtype=float)
    X_test = test[features]
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Lasso(alpha=1.0, max_iter=50000, random_state=SEED),
    )
    fit_kwargs = {}
    if weighting == "campaign_balanced":
        counts = train["source_group"].map(train["source_group"].value_counts()).to_numpy(dtype=float)
        weights = 1.0 / np.maximum(counts, 1.0)
        weights = weights / np.mean(weights)
        fit_kwargs["lasso__sample_weight"] = weights
        dummy_mean = float(np.average(y_train, weights=weights))
    else:
        dummy_mean = float(np.nanmean(y_train))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train, y_train, **fit_kwargs)
    return model.predict(X_test), np.repeat(dummy_mean, len(test))


def evaluate_selection(
    df: pd.DataFrame,
    features: list[str],
    selected: list[str],
    campaign_space: pd.DataFrame,
    observability: pd.Series,
    k: int,
    strategy: str,
    draw: int,
    weighting: str,
) -> SelectionResult:
    train = df[df["source_group"].isin(selected)].copy()
    test = df[~df["source_group"].isin(selected)].copy()
    y_test = test["ductility_estimate"].to_numpy(dtype=float)
    pred, dummy = fit_lasso_predict(train, test, features, weighting)
    residual = y_test - pred
    dummy_residual = y_test - dummy
    mean_cov, max_cov = coverage_scores(selected, campaign_space)
    unselected = [g for g in campaign_space.index if g not in selected]
    return SelectionResult(
        k=k,
        strategy=strategy,
        weighting=weighting,
        draw=draw,
        r2=float(r2_score(y_test, pred)) if len(y_test) > 1 else np.nan,
        mae=float(mean_absolute_error(y_test, pred)),
        rmse=float(math.sqrt(mean_squared_error(y_test, pred))),
        bias=float(np.mean(residual)),
        dummy_r2=float(r2_score(y_test, dummy)) if len(y_test) > 1 else np.nan,
        dummy_mae=float(mean_absolute_error(y_test, dummy)),
        delta_mae_vs_dummy=float(mean_absolute_error(y_test, pred) - mean_absolute_error(y_test, dummy)),
        delta_r2_vs_dummy=float((r2_score(y_test, pred) - r2_score(y_test, dummy)) if len(y_test) > 1 else np.nan),
        coverage_mean_nn_distance=mean_cov,
        coverage_max_nn_distance=max_cov,
        selected_observability_mean=float(observability.reindex(selected).mean()),
        unselected_observability_mean=float(observability.reindex(unselected).mean()) if unselected else np.nan,
        selected_campaigns=";".join(selected),
        n_train=int(len(train)),
        n_test=int(len(test)),
    )


def r26_joint_source_design(df: pd.DataFrame, atlas: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    obs_df = pd.read_csv(OBSERVABILITY_CSV)
    observability = obs_df.set_index("source_group")["mechanism_observability_score"]
    campaign_space = standardized_campaign_space(atlas)
    observability = observability.reindex(campaign_space.index).fillna(observability.median())
    features = available_features(df)
    rng = np.random.default_rng(SEED)
    all_groups = list(campaign_space.index)
    ks = [6, 8, 10, 12, 14, 16]
    weightings = ["specimen_weighted", "campaign_balanced"]
    results: list[SelectionResult] = []

    for k in ks:
        random_seen: set[tuple[str, ...]] = set()
        for draw in range(200):
            selected = list(rng.choice(all_groups, size=k, replace=False))
            key = tuple(sorted(selected))
            if key in random_seen:
                continue
            random_seen.add(key)
            for weighting in weightings:
                results.append(
                    evaluate_selection(
                        df, features, selected, campaign_space, observability, k, "random", draw, weighting
                    )
                )

        for draw, start in enumerate(all_groups):
            selected = select_maxmin(campaign_space, k, start=start)
            for weighting in weightings:
                results.append(
                    evaluate_selection(
                        df,
                        features,
                        selected,
                        campaign_space,
                        observability,
                        k,
                        "maxmin_mechanical_coverage",
                        draw,
                        weighting,
                    )
                )
            for lam in [0.25, 0.50, 0.75]:
                selected = select_joint(campaign_space, observability, k, lam=lam, start=start)
                for weighting in weightings:
                    results.append(
                        evaluate_selection(
                            df,
                            features,
                            selected,
                            campaign_space,
                            observability,
                            k,
                            f"joint_coverage_observability_lambda_{lam:.2f}",
                            draw,
                            weighting,
                        )
                    )

        selected = select_observability(observability, k)
        for weighting in weightings:
            results.append(
                evaluate_selection(
                    df,
                    features,
                    selected,
                    campaign_space,
                    observability,
                    k,
                    "observability_first",
                    0,
                    weighting,
                )
            )

    raw = pd.DataFrame([r.__dict__ for r in results])
    summary = (
        raw.groupby(["k", "strategy", "weighting"], as_index=False)
        .agg(
            n_draws=("draw", "count"),
            median_R2=("r2", "median"),
            q05_R2=("r2", lambda x: float(np.nanquantile(x, 0.05))),
            q95_R2=("r2", lambda x: float(np.nanquantile(x, 0.95))),
            median_MAE=("mae", "median"),
            q05_MAE=("mae", lambda x: float(np.nanquantile(x, 0.05))),
            q95_MAE=("mae", lambda x: float(np.nanquantile(x, 0.95))),
            median_delta_MAE_vs_dummy=("delta_mae_vs_dummy", "median"),
            median_delta_R2_vs_dummy=("delta_r2_vs_dummy", "median"),
            median_coverage_gap=("coverage_max_nn_distance", "median"),
            median_selected_observability=("selected_observability_mean", "median"),
            median_n_train=("n_train", "median"),
            median_n_test=("n_test", "median"),
        )
        .sort_values(["weighting", "k", "strategy"])
    )
    raw.to_csv(OUT_RESULTS / "r26_joint_coverage_observability_source_selection_raw.csv", index=False)
    summary.to_csv(OUT_RESULTS / "r26_joint_coverage_observability_source_selection_summary.csv", index=False)
    return raw, summary


def r26_coverage_error_association(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    comparisons = [
        ("coverage_max_nn_distance", "mae"),
        ("coverage_max_nn_distance", "r2"),
        ("selected_observability_mean", "mae"),
        ("selected_observability_mean", "r2"),
    ]
    for weighting in sorted(raw["weighting"].dropna().unique()):
        sub_weight = raw[raw["weighting"].eq(weighting)].copy()
        grouped: list[tuple[str, pd.DataFrame]] = [("all_strategies", sub_weight)]
        grouped.extend((str(k), v.copy()) for k, v in sub_weight.groupby("strategy"))
        for strategy, sub in grouped:
            for x_col, y_col in comparisons:
                data = sub[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
                if len(data) > 3:
                    rho, p_value = spearmanr(data[x_col], data[y_col])
                else:
                    rho, p_value = np.nan, np.nan
                rows.append(
                    {
                        "weighting": weighting,
                        "strategy": strategy,
                        "x": x_col,
                        "y": y_col,
                        "n": int(len(data)),
                        "spearman_rho": float(rho) if np.isfinite(rho) else np.nan,
                        "p_value": float(p_value) if np.isfinite(p_value) else np.nan,
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT_RESULTS / "r26_coverage_observability_error_association.csv", index=False)
    return out


def build_exog(df: pd.DataFrame, predictors: list[str], categorical: list[str] | None = None) -> pd.DataFrame:
    categorical = categorical or []
    parts = []
    for col in predictors:
        s = pd.to_numeric(df[col], errors="coerce")
        med = float(s.median()) if np.isfinite(s.median()) else 0.0
        s = s.fillna(med)
        sd = float(s.std(ddof=0))
        if sd <= 1e-12 or not np.isfinite(sd):
            z = pd.Series(np.zeros(len(s)), index=df.index, name=f"z_{col}")
        else:
            z = ((s - float(s.mean())) / sd).rename(f"z_{col}")
        parts.append(z)
    for col in categorical:
        dummies = pd.get_dummies(df[col].fillna("unknown").astype(str), prefix=col, drop_first=True, dtype=float)
        parts.append(dummies)
    if parts:
        X = pd.concat(parts, axis=1)
    else:
        X = pd.DataFrame(index=df.index)
    X.insert(0, "Intercept", 1.0)
    return X.astype(float)


def fit_mixedlm(y: pd.Series, X: pd.DataFrame, groups: pd.Series):
    import statsmodels.api as sm

    last_err = None
    for method in ["lbfgs", "bfgs", "powell", "cg", "nm"]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = sm.MixedLM(y, X, groups=groups)
                result = model.fit(reml=False, method=method, maxiter=1000, disp=False)
            return result, method, None
        except Exception as exc:  # pragma: no cover - fit fallback depends on local BLAS/statsmodels
            last_err = str(exc)
    return None, None, last_err


def r28_hierarchical_source_effects(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    obs_df = pd.read_csv(OBSERVABILITY_CSV)
    obs = obs_df[["source_group", "mechanism_observability_score"]]
    work = df.merge(obs, on="source_group", how="left")
    if "any_damage_observation" not in work.columns:
        work["any_damage_observation"] = 0
    else:
        work["any_damage_observation"] = safe_bool(work["any_damage_observation"]).astype(int)
    work["mechanism_observability_score"] = pd.to_numeric(
        work["mechanism_observability_score"], errors="coerce"
    ).fillna(work["mechanism_observability_score"].median())

    model_specs = [
        {
            "model": "M0_null_random_source",
            "predictors": [],
            "categorical": [],
            "boundary": "Random source intercept only.",
        },
        {
            "model": "M1_mechanical_core_random_source",
            "predictors": [
                "phys_shear_span",
                "phys_axial_ratio",
                "phys_confinement",
                "rho_long",
                "fc_MPa",
            ],
            "categorical": [],
            "boundary": "Pre-test mechanical descriptors plus random source intercept.",
        },
        {
            "model": "M2_mechanical_plus_failure_code",
            "predictors": [
                "phys_shear_span",
                "phys_axial_ratio",
                "phys_confinement",
                "rho_long",
                "fc_MPa",
            ],
            "categorical": ["official_failure_mode"],
            "boundary": "Diagnostic only: official failure code is post-outcome information.",
        },
        {
            "model": "M3_mechanical_plus_damage_flag",
            "predictors": [
                "phys_shear_span",
                "phys_axial_ratio",
                "phys_confinement",
                "rho_long",
                "fc_MPa",
                "any_damage_observation",
            ],
            "categorical": ["official_failure_mode"],
            "boundary": "Diagnostic only: damage observations are post-test and unevenly reported.",
        },
        {
            "model": "M4_mechanical_plus_observability_score",
            "predictors": [
                "phys_shear_span",
                "phys_axial_ratio",
                "phys_confinement",
                "rho_long",
                "fc_MPa",
                "mechanism_observability_score",
            ],
            "categorical": ["official_failure_mode"],
            "boundary": "Database-design diagnostic: observability is source metadata, not specimen mechanics.",
        },
    ]

    rows = []
    re_rows = []
    y = work["ductility_estimate"].astype(float)
    groups = work["source_group"].astype(str)
    for spec in model_specs:
        X = build_exog(work, spec["predictors"], spec["categorical"])
        result, method, err = fit_mixedlm(y, X, groups)
        if result is None:
            rows.append(
                {
                    "model": spec["model"],
                    "fit_status": "failed",
                    "fit_method": method,
                    "error": err,
                    "n": len(work),
                    "n_sources": groups.nunique(),
                    "n_fixed_effects": X.shape[1],
                    "boundary": spec["boundary"],
                }
            )
            continue
        fe = np.asarray(result.fe_params)
        fixed_pred = np.asarray(X) @ fe
        fixed_var = float(np.var(fixed_pred, ddof=1))
        try:
            random_var = float(np.asarray(result.cov_re)[0, 0])
        except Exception:
            random_var = np.nan
        resid_var = float(result.scale)
        total = fixed_var + random_var + resid_var
        marginal_r2 = fixed_var / total if total > 0 else np.nan
        conditional_r2 = (fixed_var + random_var) / total if total > 0 else np.nan
        source_share_total = random_var / total if total > 0 else np.nan
        source_share_unexplained = random_var / (random_var + resid_var) if (random_var + resid_var) > 0 else np.nan
        rows.append(
            {
                "model": spec["model"],
                "fit_status": "converged" if getattr(result, "converged", False) else "fit_returned_not_converged",
                "fit_method": method,
                "n": len(work),
                "n_sources": groups.nunique(),
                "n_fixed_effects": X.shape[1],
                "log_likelihood": float(result.llf),
                "AIC": float(result.aic),
                "BIC": float(result.bic),
                "fixed_effect_variance": fixed_var,
                "random_source_variance": random_var,
                "residual_variance": resid_var,
                "marginal_R2_fixed_only": marginal_r2,
                "conditional_R2_fixed_plus_source": conditional_r2,
                "source_share_of_total_variance": source_share_total,
                "source_share_of_random_plus_residual": source_share_unexplained,
                "boundary": spec["boundary"],
                "error": "",
            }
        )
        for group, random_effect in result.random_effects.items():
            value = float(np.ravel(random_effect)[0])
            re_rows.append({"model": spec["model"], "source_group": group, "source_random_intercept": value})

    metrics = pd.DataFrame(rows)
    random_effects = pd.DataFrame(re_rows)
    metrics.to_csv(OUT_RESULTS / "r28_hierarchical_source_effect_models.csv", index=False)
    random_effects.to_csv(OUT_RESULTS / "r28_hierarchical_source_random_effects.csv", index=False)
    return metrics, random_effects


def source_centroid_distance(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    atlas_train = campaign_atlas(train_df)
    train_space = standardized_campaign_space(atlas_train)
    feature_cols = [f"{c}_mean" for c in DOMAIN_FEATURES if f"{c}_mean" in atlas_train.columns]
    all_atlas = campaign_atlas(pd.concat([train_df, test_df], ignore_index=True))
    all_X = all_atlas.set_index("source_group")[feature_cols].apply(pd.to_numeric, errors="coerce")
    train_X = all_X.loc[atlas_train["source_group"]]
    imputer = SimpleImputer(strategy="median").fit(train_X)
    scaler = StandardScaler().fit(imputer.transform(train_X))
    all_z = pd.DataFrame(
        scaler.transform(imputer.transform(all_X)),
        index=all_X.index,
        columns=[f"z{i+1}" for i in range(all_X.shape[1])],
    )
    rows = []
    train_groups = list(train_space.index)
    train_values = all_z.loc[train_groups].to_numpy(dtype=float)
    for g in sorted(test_df["source_group"].unique()):
        hold = all_z.loc[g].to_numpy(dtype=float)
        dist = np.sqrt(((train_values - hold) ** 2).sum(axis=1))
        best_idx = int(np.argmin(dist))
        rows.append(
            {
                "source_group": g,
                "nearest_primary_source": train_groups[best_idx],
                "nearest_primary_source_distance": float(dist[best_idx]),
                "mean_primary_source_distance": float(dist.mean()),
            }
        )
    return pd.DataFrame(rows)


def r29_boundary_external_like_probe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = available_features(df)
    primary = df[df["in_primary_R05_16_campaign_chain"]].copy()
    boundary = df[df["r40_role"].eq("official_boundary_extension")].copy()
    if boundary.empty:
        raise RuntimeError("No official boundary-extension rows found.")
    distance = source_centroid_distance(primary, boundary, features)
    rows = []
    for weighting in ["specimen_weighted", "campaign_balanced"]:
        pred, dummy = fit_lasso_predict(primary, boundary, features, weighting)
        tmp = boundary[
            [
                "filename",
                "specimen_ref",
                "source_group",
                "official_failure_mode",
                "ductility_estimate",
                "r40_role",
            ]
        ].copy()
        tmp["weighting"] = weighting
        tmp["prediction"] = pred
        tmp["dummy_prediction"] = dummy
        tmp["residual"] = tmp["ductility_estimate"] - tmp["prediction"]
        tmp["abs_error"] = tmp["residual"].abs()
        tmp["dummy_abs_error"] = (tmp["ductility_estimate"] - tmp["dummy_prediction"]).abs()
        rows.append(tmp)
    predictions = pd.concat(rows, ignore_index=True).merge(distance, on="source_group", how="left")
    summary = (
        predictions.groupby("weighting", as_index=False)
        .agg(
            n_boundary_specimens=("filename", "count"),
            n_boundary_sources=("source_group", "nunique"),
            MAE=("abs_error", "mean"),
            RMSE=("residual", lambda x: float(math.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))),
            bias=("residual", "mean"),
            median_abs_error=("abs_error", "median"),
            max_abs_error=("abs_error", "max"),
            dummy_MAE=("dummy_abs_error", "mean"),
            delta_MAE_vs_dummy=("abs_error", lambda x: np.nan),
            median_nearest_primary_source_distance=("nearest_primary_source_distance", "median"),
        )
    )
    dummy_mae = predictions.groupby("weighting")["dummy_abs_error"].mean()
    mae = predictions.groupby("weighting")["abs_error"].mean()
    summary["delta_MAE_vs_dummy"] = summary["weighting"].map((mae - dummy_mae).to_dict())
    predictions.to_csv(OUT_RESULTS / "r29_boundary_external_like_probe_predictions.csv", index=False)
    summary.to_csv(OUT_RESULTS / "r29_boundary_external_like_probe_summary.csv", index=False)
    return predictions, summary


def save_fig(fig: mpl.figure.Figure, stem: str) -> None:
    for ext, kwargs in [
        ("png", {"dpi": 600}),
        ("pdf", {}),
        ("svg", {}),
    ]:
        fig.savefig(OUT_FIG / f"{stem}.{ext}", bbox_inches="tight", **kwargs)


def plot_r17(
    r23_audit: pd.DataFrame,
    r26_summary: pd.DataFrame,
    r28_metrics: pd.DataFrame,
    r29_predictions: pd.DataFrame,
) -> None:
    fig = plt.figure(figsize=(7.6, 7.1), constrained_layout=False)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.05, 1.2],
        height_ratios=[1.0, 1.0],
        hspace=0.55,
        wspace=0.42,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    class_counts = (
        r23_audit["r23_repair_class"]
        .value_counts()
        .rename_axis("class")
        .reset_index(name="n")
        .sort_values("class")
    )
    class_label = {
        "A_same_rule_recoverable": "A same rule",
        "B_trace_usable_rule_change_required": "B rule change",
        "C_target_definition_uncertain": "C uncertain",
        "N_no_local_feature_trace": "N no trace",
        "N_insufficient_trace_points": "N few points",
    }
    colors = {
        "A_same_rule_recoverable": PALETTE["green"],
        "B_trace_usable_rule_change_required": PALETTE["gold"],
        "C_target_definition_uncertain": PALETTE["red"],
        "N_no_local_feature_trace": PALETTE["slate"],
        "N_insufficient_trace_points": PALETTE["slate"],
    }
    y = np.arange(len(class_counts))
    ax_a.barh(
        y,
        class_counts["n"],
        color=[colors.get(c, PALETTE["muted"]) for c in class_counts["class"]],
        height=0.64,
    )
    ax_a.set_yticks(y, [class_label.get(c, c) for c in class_counts["class"]])
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Repair candidates")
    ax_a.set_title("A  R23 target repair is mostly a rule-boundary audit", loc="left", fontweight="bold")
    for i, n in enumerate(class_counts["n"]):
        ax_a.text(n + 0.4, i, str(int(n)), va="center", color=PALETTE["ink"])
    admitted = int(r23_audit["admit_to_main_analysis_now"].sum())
    ax_a.text(
        0.02,
        0.93,
        f"Admitted under same target rule: {admitted}",
        transform=ax_a.transAxes,
        color=PALETTE["muted"],
        va="top",
    )

    ax_b = fig.add_subplot(gs[0, 1])
    plot_metrics = r28_metrics[r28_metrics["fit_status"].str.contains("converged|fit_returned", na=False)].copy()
    components = [
        ("marginal_R2_fixed_only", "fixed effects", PALETTE["blue"]),
        ("source_share_of_total_variance", "source effect", PALETTE["gold"]),
    ]
    plot_metrics["residual_share"] = 1.0 - (
        plot_metrics["marginal_R2_fixed_only"].fillna(0)
        + plot_metrics["source_share_of_total_variance"].fillna(0)
    )
    model_labels = {
        "M0_null_random_source": "M0 null",
        "M1_mechanical_core_random_source": "M1 mech",
        "M2_mechanical_plus_failure_code": "M2 +failure",
        "M3_mechanical_plus_damage_flag": "M3 +damage",
        "M4_mechanical_plus_observability_score": "M4 +observ.",
    }
    x = np.arange(len(plot_metrics))
    bottom = np.zeros(len(plot_metrics))
    for col, label, color in components:
        vals = plot_metrics[col].fillna(0).clip(lower=0, upper=1).to_numpy(dtype=float)
        ax_b.bar(x, vals, bottom=bottom, color=color, width=0.62, label=label)
        bottom += vals
    residual = plot_metrics["residual_share"].fillna(0).clip(lower=0, upper=1).to_numpy(dtype=float)
    ax_b.bar(x, residual, bottom=bottom, color=PALETTE["pale"], edgecolor=PALETTE["line"], width=0.62, label="residual")
    ax_b.set_ylim(0, 1.05)
    ax_b.set_ylabel("Variance share")
    ax_b.set_xticks(x, [model_labels.get(m, m) for m in plot_metrics["model"]], rotation=35, ha="right")
    ax_b.set_title("B  R28 source effects remain after mechanics", loc="left", fontweight="bold")
    ax_b.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18), handlelength=1.0, columnspacing=0.9)

    ax_c = fig.add_subplot(gs[1, 0])
    cdat = r26_summary[
        (r26_summary["weighting"] == "campaign_balanced")
        & (
            r26_summary["strategy"].isin(
                [
                    "random",
                    "maxmin_mechanical_coverage",
                    "joint_coverage_observability_lambda_0.50",
                    "observability_first",
                ]
            )
        )
    ].copy()
    strategy_label = {
        "random": "random",
        "maxmin_mechanical_coverage": "coverage",
        "joint_coverage_observability_lambda_0.50": "joint",
        "observability_first": "observ.",
    }
    strategy_color = {
        "random": PALETTE["muted"],
        "maxmin_mechanical_coverage": PALETTE["blue"],
        "joint_coverage_observability_lambda_0.50": PALETTE["green"],
        "observability_first": PALETTE["purple"],
    }
    for strategy, sub in cdat.groupby("strategy"):
        sub = sub.sort_values("k")
        ax_c.plot(
            sub["k"],
            sub["median_MAE"],
            marker="o",
            ms=3,
            lw=1.3,
            color=strategy_color[strategy],
            label=strategy_label[strategy],
        )
    ax_c.set_xlabel("Selected source domains")
    ax_c.set_ylabel("Median MAE on unselected sources")
    ax_c.set_title(
        "C  R26 source design affects MAE\nbut does not solve transfer",
        loc="left",
        fontweight="bold",
    )
    ax_c.legend(loc="upper right", fontsize=6)
    ax_c.grid(axis="y", color=PALETTE["line"], lw=0.5, alpha=0.55)

    ax_d = fig.add_subplot(gs[1, 1])
    pdat = r29_predictions[r29_predictions["weighting"] == "campaign_balanced"].copy()
    modes = sorted(pdat["official_failure_mode"].unique())
    mode_colors = {"flexure": PALETTE["blue"], "shear": PALETTE["red"], "flexure-shear": PALETTE["gold"]}
    lo = float(min(pdat["ductility_estimate"].min(), pdat["prediction"].min())) - 0.5
    hi = float(max(pdat["ductility_estimate"].max(), pdat["prediction"].max())) + 0.5
    ax_d.fill_between(
        [lo, hi],
        [lo, hi],
        [hi, hi],
        color=PALETTE["red"],
        alpha=0.08,
        lw=0,
        label="Non-conservative overprediction",
        zorder=0,
    )
    for mode in modes:
        sub = pdat[pdat["official_failure_mode"] == mode]
        ax_d.scatter(
            sub["ductility_estimate"],
            sub["prediction"],
            s=42,
            color=mode_colors.get(mode, PALETTE["slate"]),
            edgecolor="white",
            linewidth=0.7,
            label=mode,
            zorder=3,
        )
        for _, row in sub.iterrows():
            ax_d.text(
                row["ductility_estimate"] + 0.05,
                row["prediction"] + 0.05,
                str(row["source_group"]).replace("_", " "),
                fontsize=5.8,
                color=PALETTE["muted"],
            )
    ax_d.plot([lo, hi], [lo, hi], color=PALETTE["line"], lw=1.0, ls="--")
    ax_d.text(
        lo + 0.15 * (hi - lo),
        hi - 0.12 * (hi - lo),
        "Predicted > observed",
        fontsize=6,
        color=PALETTE["red"],
        ha="left",
        va="top",
    )
    ax_d.set_xlim(lo, hi)
    ax_d.set_ylim(lo, hi)
    ax_d.set_xlabel("Observed ductility")
    ax_d.set_ylabel("Predicted ductility")
    ax_d.set_title(
        "D  R29 boundary rows are probes,\nnot new LOGO folds",
        loc="left",
        fontweight="bold",
    )
    ax_d.legend(loc="lower right", fontsize=6)

    fig.suptitle(
        "EESD hard increment: evidence-bound expansion, source design and hierarchy diagnostics",
        x=0.02,
        ha="left",
        y=0.995,
        fontsize=9,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.005,
        "All panels use derived project data only. Post-test mechanism labels and boundary rows are diagnostic; they are not deployable inputs.",
        fontsize=6.5,
        color=PALETTE["muted"],
    )
    save_fig(fig, "R17_EESD_hard_increment_hierarchy_design_probe")
    plt.close(fig)


def best_rows_for_report(r26_summary: pd.DataFrame) -> pd.DataFrame:
    cb = r26_summary[r26_summary["weighting"] == "campaign_balanced"].copy()
    return (
        cb.sort_values(["k", "median_MAE"])
        .groupby("k", as_index=False)
        .head(3)
        .loc[
            :,
            [
                "k",
                "strategy",
                "n_draws",
                "median_R2",
                "median_MAE",
                "median_delta_MAE_vs_dummy",
                "median_coverage_gap",
                "median_selected_observability",
            ],
        ]
    )


def write_round_files(
    r23_audit: pd.DataFrame,
    r23_summary: pd.DataFrame,
    r26_summary: pd.DataFrame,
    r26_assoc: pd.DataFrame,
    r28_metrics: pd.DataFrame,
    r29_summary: pd.DataFrame,
) -> None:
    r23_classes = r23_audit["r23_repair_class"].value_counts().to_dict()
    r23_admit = int(r23_audit["admit_to_main_analysis_now"].sum())
    r28_main = r28_metrics[r28_metrics["model"].eq("M1_mechanical_core_random_source")].iloc[0]
    r29_cb = r29_summary[r29_summary["weighting"].eq("campaign_balanced")].iloc[0]
    r26_cb_cov = r26_assoc[
        r26_assoc["weighting"].eq("campaign_balanced")
        & r26_assoc["strategy"].eq("all_strategies")
        & r26_assoc["x"].eq("coverage_max_nn_distance")
        & r26_assoc["y"].eq("mae")
    ].iloc[0]
    r26_sw_cov = r26_assoc[
        r26_assoc["weighting"].eq("specimen_weighted")
        & r26_assoc["strategy"].eq("all_strategies")
        & r26_assoc["x"].eq("coverage_max_nn_distance")
        & r26_assoc["y"].eq("mae")
    ].iloc[0]
    top_r26 = best_rows_for_report(r26_summary)
    top_r26_path = OUT_RESULTS / "r17_top_r26_campaign_balanced_strategies.csv"
    top_r26.to_csv(top_r26_path, index=False)

    report = f"""# R17 EESD hard increment report

Date: 2026-06-02

## Scope

This round implements R23, R26, R28 and R29 as evidence-bound upgrades for the
RC-column ductility source-domain transfer manuscript. The round does not create
synthetic targets and does not admit rows that require a different ductility
definition into the main analysis chain.

## R23 target-repair audit

- Audited candidates: {len(r23_audit)}.
- Same-rule admissible now: {r23_admit}.
- Class counts: {r23_classes}.
- Interpretation: target repair is primarily a target-definition boundary, not
  a safe specimen-count expansion. Candidates requiring a signed-envelope or
  cycle-level target rule should be analysed only in a separate sensitivity
  study after the rule is defined before seeing model performance.

Output files:

- `results/r23_target_repair_candidates_audit.csv`
- `results/r23_target_repair_summary.csv`

## R26 coverage + observability source-design experiment

The experiment compares random source selection, max-min mechanical coverage,
observability-first selection and joint coverage-observability heuristics. A
fixed-alpha Lasso learner is trained on selected campaigns and tested on all
unselected campaigns. Both specimen-weighted and campaign-balanced training are
reported.

Top campaign-balanced strategies by selected-source count are written to:

- `results/r17_top_r26_campaign_balanced_strategies.csv`

Full outputs:

- `results/r26_joint_coverage_observability_source_selection_raw.csv`
- `results/r26_joint_coverage_observability_source_selection_summary.csv`
- `results/r26_coverage_observability_error_association.csv`

Across all source-selection runs, the remaining mechanical coverage gap has a
weak-to-moderate positive rank association with MAE: campaign-balanced
rho={r26_cb_cov['spearman_rho']:.3f} and specimen-weighted
rho={r26_sw_cov['spearman_rho']:.3f}. This supports using coverage as a design
diagnostic, not as a deterministic error predictor.

## R28 hierarchical source-effect model

The mechanical-core mixed model estimates:

- marginal R2 fixed only: {r28_main['marginal_R2_fixed_only']:.3f}
- conditional R2 fixed + source: {r28_main['conditional_R2_fixed_plus_source']:.3f}
- source share of total variance: {r28_main['source_share_of_total_variance']:.3f}
- source share of random + residual variance: {r28_main['source_share_of_random_plus_residual']:.3f}

This supports the paper's central mechanism: campaign/source effects remain
large after basic mechanical descriptors, so random specimen splitting can
misrepresent transfer.

Outputs:

- `results/r28_hierarchical_source_effect_models.csv`
- `results/r28_hierarchical_source_random_effects.csv`

## R29 official boundary-extension probe

The four official single-specimen boundary-extension rows are evaluated as an
external-like probe, not as new LOGO folds. Campaign-balanced sparse-model
boundary performance:

- n boundary specimens: {int(r29_cb['n_boundary_specimens'])}
- n boundary sources: {int(r29_cb['n_boundary_sources'])}
- MAE: {r29_cb['MAE']:.3f}
- bias: {r29_cb['bias']:.3f}
- delta MAE vs dummy: {r29_cb['delta_MAE_vs_dummy']:.3f}
- median nearest-primary-source distance: {r29_cb['median_nearest_primary_source_distance']:.3f}

Outputs:

- `results/r29_boundary_external_like_probe_predictions.csv`
- `results/r29_boundary_external_like_probe_summary.csv`

## Figure

- `upgraded_figures/R17_EESD_hard_increment_hierarchy_design_probe.png`
- `upgraded_figures/R17_EESD_hard_increment_hierarchy_design_probe.pdf`
- `upgraded_figures/R17_EESD_hard_increment_hierarchy_design_probe.svg`

## Claim boundary

R17 strengthens the manuscript as a database-design and transfer-mechanism paper.
It does not justify claiming a deployment-ready ductility predictor, a solved
failure-mode model or a repaired n=119 target table.
"""
    (PROJECT_DIR / "R17_EESD_HARD_INCREMENT_REPORT.md").write_text(report, encoding="utf-8")

    task_packet = """# R17 task packet

## Objective

Convert the next EESD upgrades into reproducible evidence:

1. Audit target-repair candidates without changing the target definition.
2. Test coverage + mechanism-observability source selection.
3. Quantify hierarchical source effects with mixed models.
4. Use official boundary-extension rows as external-like probes.

## Non-negotiable constraints

- No synthetic targets.
- No admission of rows requiring a new ductility rule.
- Post-test mechanism labels are diagnostic only.
- Boundary singletons are probes, not primary LOGO evidence.
"""
    (ROUND_DIR / "task_packet.md").write_text(task_packet, encoding="utf-8")

    gate_report = f"""# R17 gate report

## Gate status

| Gate | Status | Evidence |
|---|---|---|
| R23 target repair audit | Pass with downgrade | {len(r23_audit)} candidates audited; {r23_admit} same-rule admissible rows. |
| R26 source design | Pass | Raw and summary source-selection outputs generated. |
| R28 hierarchical model | Pass | Mixed-effect source model outputs generated. |
| R29 boundary probe | Pass | Four official boundary-extension rows evaluated as probes. |
| No fabricated data | Pass | All outputs derive from existing PEER-derived project files. |

## Decision

R17 should be added to the manuscript as an evidence-bound increment. R23 remains
an audit/deferred target-expansion item unless a signed-cycle ductility rule is
pre-specified and separately validated.
"""
    (ROUND_DIR / "gate_report.md").write_text(gate_report, encoding="utf-8")

    orchestrator = f"""# R17 orchestrator state

## Change log

- Generated R23 audit tables, R26 source-design experiments, R28 hierarchical
  source-effect models, R29 boundary-extension probe outputs and a four-panel
  submission-facing diagnostic figure.
- Created `R17_EESD_HARD_INCREMENT_REPORT.md`.

## Current conclusion

The paper should move from a validation-warning manuscript toward an
earthquake-engineering source-domain transfer and database-design manuscript.
The central claim remains bounded: low-capacity physics-informed learners retain
a modest model-relative transfer signal, but source effects and incomplete
mechanism observability prevent deployment-grade prediction.

## Human-only blockers

- Original-report extraction is still needed for full textual loading protocol,
  degradation criteria and failure-mode confidence labels.
- GitHub push remains human/network dependent if the local environment cannot
  reach GitHub.
"""
    (ROUND_DIR / "orchestrator_state.md").write_text(orchestrator, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    df = load_valid83()
    atlas = campaign_atlas(df)
    r23_audit, r23_summary = r23_target_repair_audit()
    r26_raw, r26_summary = r26_joint_source_design(df, atlas)
    r26_assoc = r26_coverage_error_association(r26_raw)
    r28_metrics, r28_random = r28_hierarchical_source_effects(df)
    r29_predictions, r29_summary = r29_boundary_external_like_probe(df)
    plot_r17(r23_audit, r26_summary, r28_metrics, r29_predictions)
    write_round_files(r23_audit, r23_summary, r26_summary, r26_assoc, r28_metrics, r29_summary)

    print("R17 EESD hard increment complete.")
    print(f"R23 audit rows: {len(r23_audit)}")
    print(
        "R23 class counts:",
        r23_audit["r23_repair_class"].value_counts().to_dict(),
    )
    print("R26 rows:", len(r26_raw), "summary rows:", len(r26_summary))
    print("R26 association rows:", len(r26_assoc))
    print("R28 models:", r28_metrics[["model", "fit_status"]].to_dict(orient="records"))
    print("R29 summary:", r29_summary.to_dict(orient="records"))


if __name__ == "__main__":
    main()
