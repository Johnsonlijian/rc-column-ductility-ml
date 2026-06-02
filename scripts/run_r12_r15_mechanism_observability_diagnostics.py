"""R12-R15 mechanism-observability and diagnostic upper-bound analyses.

This round converts the PEER official-property and XML metadata recovered in
R10-R11 into submission-facing evidence:

R12. A compact main-text mechanism metadata table.
R14. A diagnostic-only upper-bound LOGO analysis that adds official failure
     code and XML damage flags to pre-test features.
R15. A campaign-level mechanism-observability score and design-rule figure.
R16. A conservative validation-unit literature matrix v2 with verification
     status kept explicit.

Post-test failure/damage labels are never treated as deployable pre-test
predictors. They are used only to quantify how much of the remaining transfer
gap is plausibly tied to missing or uneven mechanism metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import gridspec
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_DIR / "data" / "processed" / "damage_protocol_labels_valid83_r11.csv"
DISTANCE_FILE = PROJECT_DIR / "results" / "r08_mechanical_domain_distance.csv"
R10_CAMPAIGN_FILE = PROJECT_DIR / "results" / "r10_r40_r41_expanded_logo_campaign_metrics.csv"
OUT_RESULTS = PROJECT_DIR / "results"
OUT_FIG = PROJECT_DIR / "upgraded_figures"
ROUND_DIR = PROJECT_DIR / "rounds" / "R12_R15_mechanism_observability_2026-06-02"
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
    "blue": "#2f6f9f",
    "cyan": "#48a9a6",
    "green": "#4c956c",
    "gold": "#d99a2b",
    "red": "#c44536",
    "purple": "#7b5ea7",
    "slate": "#475569",
    "pale": "#f3f4f6",
}


PRETEST_FEATURES = [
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

DAMAGE_FLAGS = [
    "damage_crushing_flag",
    "damage_spalling_flag",
    "damage_buckling_flag",
    "damage_longBarFracture_flag",
    "damage_spiralFracture_flag",
    "damage_lossAxial_flag",
    "any_damage_observation",
    "concrete_damage_flag",
    "longitudinal_bar_instability_flag",
    "transverse_reinforcement_fracture_flag",
    "axial_capacity_loss_flag",
]


@dataclass(frozen=True)
class FeatureSet:
    name: str
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...] = ()
    boundary: str = ""


def bool_to_int(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.astype(int)
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": 1, "1": 1, "yes": 1, "false": 0, "0": 0, "no": 0})
        .fillna(0)
        .astype(int)
    )


def one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def load_data() -> pd.DataFrame:
    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)
    df = pd.read_csv(DATA_FILE)
    df = df.dropna(subset=["source_group", "ductility_estimate"]).copy()
    for col in PRETEST_FEATURES + ["ductility_estimate"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in DAMAGE_FLAGS:
        if col in df.columns:
            df[col] = bool_to_int(df[col])
        else:
            df[col] = 0
    df["official_failure_mode"] = (
        df["official_failure_mode"].fillna("unknown").astype(str).str.strip()
    )
    df["has_xml_comment"] = (
        df.get("xml_comments", pd.Series([""] * len(df)))
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .astype(int)
    )
    df["has_force_displacement_link"] = (
        df.get("xml_data_link", pd.Series([""] * len(df)))
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .astype(int)
    )
    df["has_loading_context"] = (
        df.get("xml_configuration", pd.Series([""] * len(df)))
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .astype(int)
    )
    df["has_xml_damage_block"] = (
        df.get("xml_damage_source_confidence", pd.Series([""] * len(df)))
        .fillna("")
        .astype(str)
        .str.contains("PEER_XML_damage", case=False, regex=False)
        .astype(int)
    )
    df["has_official_failure_code"] = df["official_failure_mode"].ne("unknown").astype(int)
    df["has_degradation_event_field"] = (
        df.get("degradation_criterion_status", pd.Series([""] * len(df)))
        .fillna("")
        .astype(str)
        .str.contains("damage_event", case=False, regex=False)
        .astype(int)
    )
    return df


def build_feature_sets(df: pd.DataFrame) -> list[FeatureSet]:
    pre = tuple(c for c in PRETEST_FEATURES if c in df.columns)
    damage = tuple(c for c in DAMAGE_FLAGS if c in df.columns)
    return [
        FeatureSet(
            "pretest_only",
            pre,
            (),
            "Deployable descriptor set: geometry, material, axial-load and reinforcement fields only.",
        ),
        FeatureSet(
            "pretest_plus_failure_code",
            pre,
            ("official_failure_mode",),
            "Diagnostic only: official failure code is not known before test failure.",
        ),
        FeatureSet(
            "pretest_plus_xml_damage_flags",
            pre + damage,
            (),
            "Diagnostic only: XML damage events are post-test observations.",
        ),
        FeatureSet(
            "pretest_plus_all_mechanism_labels",
            pre + damage,
            ("official_failure_mode",),
            "Diagnostic upper bound: combines post-test official failure class and XML damage flags.",
        ),
    ]


def campaign_balanced_weights(groups: pd.Series) -> np.ndarray:
    counts = groups.value_counts()
    n = len(groups)
    g = counts.shape[0]
    return groups.map(lambda x: n / (g * counts.loc[x])).to_numpy(dtype=float)


def make_lasso_pipeline(numeric_features: tuple[str, ...], categorical_features: tuple[str, ...]) -> Pipeline:
    transformers = []
    if numeric_features:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                list(numeric_features),
            )
        )
    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", one_hot_encoder()),
                    ]
                ),
                list(categorical_features),
            )
        )
    return Pipeline(
        [
            ("preprocess", ColumnTransformer(transformers, remainder="drop")),
            ("estimator", Lasso(alpha=1.0, max_iter=50000, random_state=SEED)),
        ]
    )


def make_dummy_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("estimator", DummyRegressor(strategy="mean")),
        ]
    )


def metric_block(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "R2": float(r2_score(y, p)) if len(y) >= 2 else np.nan,
        "RMSE": float(mean_squared_error(y, p) ** 0.5),
        "MAE": float(mean_absolute_error(y, p)),
        "bias": float(np.mean(p - y)),
    }


def run_logo(df: pd.DataFrame, feature_sets: list[FeatureSet]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pred_rows: list[dict] = []
    campaign_rows: list[dict] = []
    groups = sorted(df["source_group"].unique())

    # Dummy is included as the source-aware lower bound.
    for balanced in [False, True]:
        weighting = "campaign_balanced" if balanced else "specimen_weighted"
        for held_out in groups:
            train = df[df["source_group"] != held_out].copy()
            test = df[df["source_group"] == held_out].copy()
            features = [c for c in PRETEST_FEATURES if c in df.columns]
            pipe = make_dummy_pipeline()
            fit_kwargs = {}
            if balanced:
                fit_kwargs["estimator__sample_weight"] = campaign_balanced_weights(train["source_group"])
            pipe.fit(train[features], train["ductility_estimate"], **fit_kwargs)
            pred = pipe.predict(test[features])
            y = test["ductility_estimate"].to_numpy(dtype=float)
            for row, yy, pp in zip(test.to_dict("records"), y, pred):
                pred_rows.append(
                    {
                        "feature_set": "dummy_mean",
                        "model": "Dummy mean",
                        "weighting": weighting,
                        "held_out_campaign": held_out,
                        "filename": row.get("filename", ""),
                        "official_failure_mode": row.get("official_failure_mode", "unknown"),
                        "any_damage_observation": int(row.get("any_damage_observation", 0)),
                        "ductility_estimate": float(yy),
                        "prediction": float(pp),
                        "residual": float(yy - pp),
                        "abs_error": float(abs(yy - pp)),
                    }
                )
            met = metric_block(y, pred)
            campaign_rows.append(
                {
                    "feature_set": "dummy_mean",
                    "model": "Dummy mean",
                    "weighting": weighting,
                    "held_out_campaign": held_out,
                    "n": int(len(test)),
                    **met,
                }
            )

    for fs in feature_sets:
        all_cols = list(fs.numeric_features + fs.categorical_features)
        for balanced in [False, True]:
            weighting = "campaign_balanced" if balanced else "specimen_weighted"
            for held_out in groups:
                train = df[df["source_group"] != held_out].copy()
                test = df[df["source_group"] == held_out].copy()
                pipe = make_lasso_pipeline(fs.numeric_features, fs.categorical_features)
                fit_kwargs = {}
                if balanced:
                    fit_kwargs["estimator__sample_weight"] = campaign_balanced_weights(train["source_group"])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pipe.fit(train[all_cols], train["ductility_estimate"], **fit_kwargs)
                pred = pipe.predict(test[all_cols])
                y = test["ductility_estimate"].to_numpy(dtype=float)
                for row, yy, pp in zip(test.to_dict("records"), y, pred):
                    pred_rows.append(
                        {
                            "feature_set": fs.name,
                            "model": "Lasso alpha1",
                            "weighting": weighting,
                            "held_out_campaign": held_out,
                            "filename": row.get("filename", ""),
                            "official_failure_mode": row.get("official_failure_mode", "unknown"),
                            "any_damage_observation": int(row.get("any_damage_observation", 0)),
                            "ductility_estimate": float(yy),
                            "prediction": float(pp),
                            "residual": float(yy - pp),
                            "abs_error": float(abs(yy - pp)),
                        }
                    )
                met = metric_block(y, pred)
                campaign_rows.append(
                    {
                        "feature_set": fs.name,
                        "model": "Lasso alpha1",
                        "weighting": weighting,
                        "held_out_campaign": held_out,
                        "n": int(len(test)),
                        **met,
                    }
                )

    pred = pd.DataFrame(pred_rows)
    campaign = pd.DataFrame(campaign_rows)
    summary_rows = []
    for (feature_set, model, weighting), sub in pred.groupby(["feature_set", "model", "weighting"]):
        y = sub["ductility_estimate"].to_numpy(dtype=float)
        p = sub["prediction"].to_numpy(dtype=float)
        camps = campaign[
            (campaign["feature_set"] == feature_set)
            & (campaign["model"] == model)
            & (campaign["weighting"] == weighting)
        ]
        met = metric_block(y, p)
        summary_rows.append(
            {
                "feature_set": feature_set,
                "model": model,
                "weighting": weighting,
                "n_specimens": int(sub.shape[0]),
                "n_campaigns": int(sub["held_out_campaign"].nunique()),
                "global_R2": met["R2"],
                "global_RMSE": met["RMSE"],
                "global_MAE": met["MAE"],
                "global_bias": met["bias"],
                "median_campaign_MAE": float(camps["MAE"].median()),
                "mean_campaign_MAE": float(camps["MAE"].mean()),
                "max_campaign_MAE": float(camps["MAE"].max()),
                "diagnostic_status": (
                    "deployable_pretest" if feature_set == "pretest_only"
                    else "posttest_diagnostic_not_deployable"
                    if feature_set != "dummy_mean"
                    else "source_aware_dummy_baseline"
                ),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(
        ["weighting", "model", "global_R2"], ascending=[True, True, False]
    )
    return pred, campaign, summary


def source_bootstrap(pred: pd.DataFrame, n_boot: int = 3000) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    comparisons = []
    for weighting in ["specimen_weighted", "campaign_balanced"]:
        comparisons.append(("pretest_only", "dummy_mean", weighting))
        for fs in [
            "pretest_plus_failure_code",
            "pretest_plus_xml_damage_flags",
            "pretest_plus_all_mechanism_labels",
        ]:
            comparisons.append((fs, "pretest_only", weighting))

    for test_fs, ref_fs, weighting in comparisons:
        test = pred[
            (pred["feature_set"] == test_fs)
            & (pred["weighting"] == weighting)
            & (pred["model"].isin(["Lasso alpha1", "Dummy mean"]))
        ].copy()
        ref = pred[
            (pred["feature_set"] == ref_fs)
            & (pred["weighting"] == weighting)
            & (pred["model"].isin(["Lasso alpha1", "Dummy mean"]))
        ].copy()
        if test.empty or ref.empty:
            continue
        merged = test.merge(
            ref[
                [
                    "held_out_campaign",
                    "filename",
                    "ductility_estimate",
                    "prediction",
                ]
            ],
            on=["held_out_campaign", "filename", "ductility_estimate"],
            suffixes=("_test", "_ref"),
        )
        groups = np.array(sorted(merged["held_out_campaign"].unique()))
        obs = {
            "delta_R2": metric_block(
                merged["ductility_estimate"].to_numpy(float),
                merged["prediction_test"].to_numpy(float),
            )["R2"]
            - metric_block(
                merged["ductility_estimate"].to_numpy(float),
                merged["prediction_ref"].to_numpy(float),
            )["R2"],
            "delta_MAE": metric_block(
                merged["ductility_estimate"].to_numpy(float),
                merged["prediction_test"].to_numpy(float),
            )["MAE"]
            - metric_block(
                merged["ductility_estimate"].to_numpy(float),
                merged["prediction_ref"].to_numpy(float),
            )["MAE"],
        }
        d_r2 = []
        d_mae = []
        by_group = {g: merged[merged["held_out_campaign"] == g] for g in groups}
        for _ in range(n_boot):
            sampled = rng.choice(groups, size=len(groups), replace=True)
            boot = pd.concat([by_group[g] for g in sampled], ignore_index=True)
            y = boot["ductility_estimate"].to_numpy(float)
            pt = boot["prediction_test"].to_numpy(float)
            pr = boot["prediction_ref"].to_numpy(float)
            d_r2.append(metric_block(y, pt)["R2"] - metric_block(y, pr)["R2"])
            d_mae.append(metric_block(y, pt)["MAE"] - metric_block(y, pr)["MAE"])
        rows.append(
            {
                "test_feature_set": test_fs,
                "reference_feature_set": ref_fs,
                "weighting": weighting,
                "n_source_domains": int(len(groups)),
                "observed_delta_R2": obs["delta_R2"],
                "delta_R2_q025": float(np.quantile(d_r2, 0.025)),
                "delta_R2_q50": float(np.quantile(d_r2, 0.50)),
                "delta_R2_q975": float(np.quantile(d_r2, 0.975)),
                "p_delta_R2_le_0": float(np.mean(np.array(d_r2) <= 0)),
                "observed_delta_MAE": obs["delta_MAE"],
                "delta_MAE_q025": float(np.quantile(d_mae, 0.025)),
                "delta_MAE_q50": float(np.quantile(d_mae, 0.50)),
                "delta_MAE_q975": float(np.quantile(d_mae, 0.975)),
                "p_delta_MAE_ge_0": float(np.mean(np.array(d_mae) >= 0)),
                "interpretation": (
                    "positive_delta_R2_and_negative_delta_MAE_favour_test_feature_set"
                ),
            }
        )
    return pd.DataFrame(rows)


def make_metadata_table(df: pd.DataFrame) -> pd.DataFrame:
    n = int(df.shape[0])
    rows = [
        {
            "metadata_layer": "Official PEER failure code",
            "coverage": f"{int(df['has_official_failure_code'].sum())}/{n}",
            "what_it_supports": "Specimen-level coarse flexure/shear/flexure-shear stratification.",
            "boundary": "Broad official class only; not a complete damage chronology or criterion definition.",
        },
        {
            "metadata_layer": "PEER XML damage block",
            "coverage": f"{int(df['has_xml_damage_block'].sum())}/{n}",
            "what_it_supports": "Access to recorded crushing, spalling, bar instability/fracture and axial-capacity-loss fields.",
            "boundary": "Zero values are database values, not proof of physical absence of damage.",
        },
        {
            "metadata_layer": "Positive XML damage-event values",
            "coverage": f"{int(df['any_damage_observation'].sum())}/{n}",
            "what_it_supports": "Sparse post-test event observations for diagnostic stratification.",
            "boundary": "Post-test descriptors; cannot be used as deployable pre-test inputs.",
        },
        {
            "metadata_layer": "Force-displacement link",
            "coverage": f"{int(df['has_force_displacement_link'].sum())}/{n}",
            "what_it_supports": "Traceability from metadata row to cyclic response record.",
            "boundary": "Link availability is not the same as full protocol text or a uniform yield/failure definition.",
        },
        {
            "metadata_layer": "XML comments",
            "coverage": f"{int(df['has_xml_comment'].sum())}/{n}",
            "what_it_supports": "Partial notes on boundary condition, loading, geometry or report-specific caveats.",
            "boundary": "Uneven free text; absence of comments is not absence of mechanism.",
        },
        {
            "metadata_layer": "Explicit cyclic protocol / degradation criterion",
            "coverage": "partial / not uniformly encoded",
            "what_it_supports": "Defines what future extraction from original reports must recover.",
            "boundary": "Not inferred from XML; remains a formal original-report extraction task.",
        },
    ]
    return pd.DataFrame(rows)


def observability_by_campaign(df: pd.DataFrame) -> pd.DataFrame:
    component_cols = [
        "has_official_failure_code",
        "has_xml_damage_block",
        "has_force_displacement_link",
        "has_loading_context",
        "has_xml_comment",
        "any_damage_observation",
        "has_degradation_event_field",
    ]
    agg = df.groupby("source_group").agg(
        n=("ductility_estimate", "size"),
        ductility_mean=("ductility_estimate", "mean"),
        failure_modes=("official_failure_mode", lambda s: ";".join(sorted(set(map(str, s))))),
        positive_damage_rate=("any_damage_observation", "mean"),
        comment_rate=("has_xml_comment", "mean"),
        **{f"{c}_rate": (c, "mean") for c in component_cols},
    )
    agg = agg.reset_index()
    score_cols = [f"{c}_rate" for c in component_cols]
    agg["mechanism_observability_score"] = agg[score_cols].mean(axis=1)
    agg["mechanism_observability_components"] = ";".join(component_cols)

    if R10_CAMPAIGN_FILE.exists():
        camp = pd.read_csv(R10_CAMPAIGN_FILE)
        focus = camp[
            (camp["model"].astype(str).eq("Lasso alpha1"))
            & (camp["weighting"].astype(str).eq("campaign_balanced"))
        ][["held_out_campaign", "R2", "RMSE", "MAE", "bias"]]
        agg = agg.merge(
            focus,
            left_on="source_group",
            right_on="held_out_campaign",
            how="left",
        ).drop(columns=["held_out_campaign"], errors="ignore")
    if DISTANCE_FILE.exists():
        dist = pd.read_csv(DISTANCE_FILE)
        keep = [
            "source_group",
            "pca1",
            "pca2",
            "transfer_risk_index",
            "outside_training_hull",
            "nearest_source_distance",
        ]
        agg = agg.merge(dist[[c for c in keep if c in dist.columns]], on="source_group", how="left")
    return agg.sort_values("mechanism_observability_score", ascending=False)


def observability_associations(obs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for xcol in [
        "mechanism_observability_score",
        "positive_damage_rate",
        "comment_rate",
        "transfer_risk_index",
    ]:
        for ycol in ["MAE", "R2", "bias"]:
            if xcol not in obs or ycol not in obs:
                continue
            sub = obs[[xcol, ycol]].dropna()
            if sub.shape[0] < 4 or sub[xcol].nunique() < 2 or sub[ycol].nunique() < 2:
                rho = np.nan
            else:
                rho = float(
                    np.corrcoef(
                        sub[xcol].rank(method="average"),
                        sub[ycol].rank(method="average"),
                    )[0, 1]
                )
            rows.append(
                {
                    "x": xcol,
                    "y": ycol,
                    "spearman_rho_descriptive": rho,
                    "n_campaigns": int(sub.shape[0]),
                    "interpretation_boundary": "Descriptive only; not a causal test or deployable screening rule.",
                }
            )
    return pd.DataFrame(rows)


def make_r16_matrix() -> pd.DataFrame:
    rows = [
        {
            "reference_no": "[11]-[20]",
            "study_family": "Recent structural-component ML examples",
            "object_or_target": "Failure mode, strength, drift capacity, plastic hinge length or structural response",
            "validation_unit_comparison": "Usually framed around specimen/sample/fold performance in the project citation context.",
            "source_domain_treatment": "Campaign-disjoint transfer is not used here as the central comparison unless article-level methods confirm it.",
            "role_in_current_paper": "Positions the paper against high-accuracy pooled structural ML practice without accusing individual studies of error.",
            "verification_status": "Bibliographic metadata verified in project reference list; article-level validation-protocol coding remains a final literature audit item.",
        },
        {
            "reference_no": "[21]-[27]",
            "study_family": "Cross-validation, leakage and hierarchical-data methodology",
            "object_or_target": "Use-case approximation, spatial/temporal/hierarchical CV, model-selection bias and bootstrap uncertainty",
            "validation_unit_comparison": "The validation unit should approximate the intended use case and dependence structure.",
            "source_domain_treatment": "Directly supports campaign/group-aware validation when source dependence is present.",
            "role_in_current_paper": "Methodological justification for grouped/LOGO validation and source bootstrap.",
            "verification_status": "Bibliographic metadata verified; used for general validation principle.",
        },
        {
            "reference_no": "[3]-[8], [10]",
            "study_family": "Classical RC-column deformation, drift and confinement/shear mechanics",
            "object_or_target": "Ductility, deformation capacity, drift capacity, confinement and shear mechanisms",
            "validation_unit_comparison": "Calibration domain and input-definition matching, not random ML folds, define valid comparison.",
            "source_domain_treatment": "Motivates formula-domain boundaries and mechanism-aware feature selection.",
            "role_in_current_paper": "Keeps empirical formula stress tests out of the primary claim until domains are matched.",
            "verification_status": "Bibliographic metadata verified; formula-domain extraction remains a separate full-text task.",
        },
        {
            "reference_no": "[28]-[34]",
            "study_family": "Physics-informed ML and domain-generalization literature",
            "object_or_target": "Scientific-knowledge integration, invariant/generalized prediction and physics-guided structural response modelling",
            "validation_unit_comparison": "Model generalization is meaningful only relative to the target domain and constraints.",
            "source_domain_treatment": "Supports the distinction between physical signal and source-specific correlations.",
            "role_in_current_paper": "Frames low-capacity, mechanics-aware modelling as a bounded diagnostic principle.",
            "verification_status": "Bibliographic metadata verified; no claim that these methods solve the current RC-column transfer task.",
        },
        {
            "reference_no": "[37]-[39]",
            "study_family": "Interpretable structural ML and SHAP-oriented mechanism discussion",
            "object_or_target": "Failure effects, shear/flexural capacity and reliability-oriented interpretation",
            "validation_unit_comparison": "Interpretability does not by itself establish source-domain transfer.",
            "source_domain_treatment": "Used to motivate feature taxonomy and mechanism-readable diagnostics.",
            "role_in_current_paper": "Explains why this manuscript separates mechanism labels from deployable predictors.",
            "verification_status": "Bibliographic metadata verified; method-specific validation details still need article-level audit before stronger claims.",
        },
    ]
    return pd.DataFrame(rows)


def plot_figure(summary: pd.DataFrame, obs: pd.DataFrame, meta: pd.DataFrame) -> None:
    lasso = summary[(summary["model"] == "Lasso alpha1") & (summary["weighting"] == "campaign_balanced")].copy()
    order = [
        "pretest_only",
        "pretest_plus_failure_code",
        "pretest_plus_xml_damage_flags",
        "pretest_plus_all_mechanism_labels",
    ]
    lasso["feature_set"] = pd.Categorical(lasso["feature_set"], categories=order, ordered=True)
    lasso = lasso.sort_values("feature_set")

    fig = plt.figure(figsize=(7.4, 5.55), constrained_layout=False)
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.0, 1.2],
        width_ratios=[1.0, 1.15],
        hspace=0.48,
        wspace=0.46,
    )
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    labels = ["pre-test", "+ failure\ncode", "+ damage\nflags", "+ all\nmechanism"]
    colors = [PALETTE["blue"], PALETTE["gold"], PALETTE["purple"], PALETTE["red"]]
    y = np.arange(len(lasso))
    ax1.barh(y, lasso["global_R2"], color=colors, height=0.62)
    ax1.axvline(0, color=PALETTE["ink"], lw=0.8)
    ax1.set_xlim(0, max(0.075, float(lasso["global_R2"].max()) + 0.015))
    ax1.set_yticks(y, labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Global LOGO R2")
    ax1.set_title("A. Diagnostic upper-bound signal", loc="left", fontweight="bold")
    for yi, val in zip(y, lasso["global_R2"]):
        ax1.text(val + (0.01 if val >= 0 else -0.01), yi, f"{val:.2f}", va="center", ha="left" if val >= 0 else "right", fontsize=6.5)

    ax2.plot(y, lasso["global_MAE"], "-o", color=PALETTE["slate"], lw=1.4, ms=4)
    ax2.set_xticks(y, labels)
    ax2.set_ylabel("MAE")
    ax2.set_title("B. Error does not collapse after labels", loc="left", fontweight="bold")
    ax2.grid(axis="y", color=PALETTE["line"], lw=0.5)
    ymin = float(lasso["global_MAE"].min()) - 0.01
    ymax = float(lasso["global_MAE"].max()) + 0.012
    ax2.set_ylim(ymin, ymax)
    for xi, val in zip(y, lasso["global_MAE"]):
        ax2.text(xi, min(val + 0.003, ymax - 0.002), f"{val:.2f}", ha="center", va="bottom", fontsize=6.2)

    scatter = ax3.scatter(
        obs["mechanism_observability_score"],
        obs["MAE"],
        s=35 + 6 * obs["n"].astype(float),
        c=obs.get("transfer_risk_index", pd.Series(np.zeros(len(obs)))),
        cmap="viridis",
        edgecolor="white",
        linewidth=0.6,
        alpha=0.9,
    )
    ax3.set_xlabel("Mechanism-observability score")
    ax3.set_ylabel("Campaign MAE")
    ax3.set_title("C. Observability is a reporting-risk axis", loc="left", fontweight="bold")
    if obs["mechanism_observability_score"].notna().any():
        annotate = pd.concat(
            [
                obs.nlargest(2, "MAE"),
                obs.nsmallest(2, "mechanism_observability_score"),
            ]
        ).drop_duplicates("source_group")
        for _, row in annotate.iterrows():
            ax3.text(
                row["mechanism_observability_score"] + 0.004,
                row["MAE"] + 0.05,
                str(row["source_group"]),
                fontsize=5.7,
                color=PALETTE["ink"],
            )
    cbar = fig.colorbar(scatter, ax=ax3, fraction=0.042, pad=0.012)
    cbar.ax.set_title("risk", fontsize=6, pad=2)

    comp_cols = [
        "has_official_failure_code_rate",
        "has_xml_damage_block_rate",
        "has_force_displacement_link_rate",
        "has_loading_context_rate",
        "has_xml_comment_rate",
        "any_damage_observation_rate",
        "has_degradation_event_field_rate",
    ]
    comp_labels = [
        "failure\ncode",
        "damage\nblock",
        "force\nlink",
        "loading\ncontext",
        "XML\ncomment",
        "positive\ndamage",
        "event\nfield",
    ]
    heat = obs.sort_values("mechanism_observability_score", ascending=True).set_index("source_group")
    mat = heat[comp_cols].to_numpy(dtype=float)
    im = ax4.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    ax4.set_yticks(np.arange(len(heat)), heat.index, fontsize=5.4)
    ax4.set_xticks(np.arange(len(comp_cols)), comp_labels, fontsize=6)
    ax4.set_title("D. What is observable by source?", loc="left", fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if mat.shape[0] <= 22:
                tcolor = "white" if mat[i, j] > 0.65 else "#0f172a"
                ax4.text(j, i, f"{mat[i, j]:.0f}" if mat[i, j] in (0, 1) else f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=4.8, color=tcolor)
    cbar2 = fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.02)
    cbar2.ax.set_ylabel("campaign fraction", rotation=90)

    fig.suptitle(
        "Mechanism metadata improves auditability but remains a post-test diagnostic layer",
        x=0.02,
        y=0.965,
        ha="left",
        fontsize=9,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.018,
        "PEER official failure codes and XML damage fields are used as diagnostic upper-bound/context metadata, not deployable pre-test predictors.",
        fontsize=6.2,
        color=PALETTE["muted"],
    )

    OUT_FIG.mkdir(exist_ok=True, parents=True)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.88, bottom=0.12)
    stem = OUT_FIG / "R12_R15_mechanism_observability_diagnostic"
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def write_round_files(
    df: pd.DataFrame,
    meta: pd.DataFrame,
    summary: pd.DataFrame,
    boot: pd.DataFrame,
    obs: pd.DataFrame,
) -> None:
    ROUND_DIR.mkdir(parents=True, exist_ok=True)
    best = summary[(summary["model"] == "Lasso alpha1") & (summary["weighting"] == "campaign_balanced")].sort_values("global_R2", ascending=False)
    meta_md = meta.to_markdown(index=False)
    best_md = best[
        [
            "feature_set",
            "global_R2",
            "global_MAE",
            "global_bias",
            "median_campaign_MAE",
            "diagnostic_status",
        ]
    ].to_markdown(index=False, floatfmt=".3f")
    obs_md = obs[
        [
            "source_group",
            "n",
            "mechanism_observability_score",
            "positive_damage_rate",
            "comment_rate",
            "MAE",
            "transfer_risk_index",
        ]
    ].sort_values("mechanism_observability_score").head(10).to_markdown(index=False, floatfmt=".3f")

    (ROUND_DIR / "task_packet.md").write_text(
        "\n".join(
            [
                "# R12-R15 Task Packet",
                "",
                "Objective: Convert R10-R11 official failure-code and PEER XML metadata into main-text mechanism evidence, diagnostic upper-bound tests and a source-selection design rule without treating post-test labels as deployable predictors.",
                "",
                "Inputs:",
                f"- `{DATA_FILE.relative_to(PROJECT_DIR)}`",
                "- R08 mechanical-domain distance and R10 expanded LOGO campaign metrics",
                "",
                "Planned outputs:",
                "- Main-text mechanism metadata table",
                "- Diagnostic-only mechanism-label LOGO comparison",
                "- Mechanism-observability score by source campaign",
                "- Conservative validation-unit literature matrix v2",
            ]
        ),
        encoding="utf-8",
    )

    (ROUND_DIR / "gate_report.md").write_text(
        "\n".join(
            [
                "# R12-R15 Gate Report",
                "",
                "## Increment Ledger",
                "",
                "| Requested increment | Status | Evidence | Boundary |",
                "|---|---|---|---|",
                "| R12 main-text mechanism metadata table | Done | `results/r12_mechanism_metadata_maintext_table.csv` | Table reports observability, not new physical measurements. |",
                "| R14 mechanism-label diagnostic upper-bound model | Done | `results/r14_mechanism_label_upper_bound_global_metrics.csv` | Failure and damage labels are post-test diagnostics, not deployable inputs. |",
                "| R15 observability source-selection design rule | Done | `results/r15_mechanism_observability_by_campaign.csv`; `upgraded_figures/R12_R15_mechanism_observability_diagnostic.*` | Descriptive source-design rule, not causal proof. |",
                "| R16 validation-unit literature matrix | Partial | `results/r16_validation_unit_literature_matrix_v2.csv` | Bibliography verified; article-level validation-protocol coding still requires final full-text audit. |",
                "",
                "## Main-Text Metadata Table",
                "",
                meta_md,
                "",
                "## Campaign-Balanced Diagnostic LOGO Summary",
                "",
                best_md,
                "",
                "## Lowest Observability Campaigns",
                "",
                obs_md,
                "",
                "## Source Boundary",
                "",
                "All scientific quantities are derived from PEER/NISEE official property records, PEER XML detail records and local hysteresis-derived ductility targets. No synthetic or AI-generated data are used.",
            ]
        ),
        encoding="utf-8",
    )

    (ROUND_DIR / "orchestrator_state.md").write_text(
        "\n".join(
            [
                "# R12-R15 Orchestrator State",
                "",
                f"Date: 2026-06-02",
                f"Valid specimens: {df.shape[0]}",
                f"Source domains: {df['source_group'].nunique()}",
                "",
                "Change Log:",
                "- Added R12-R15 reproducible script and outputs.",
                "- Added mechanism metadata table, upper-bound diagnostics, observability scores, and literature matrix v2.",
                "- Main manuscript and supplementary text should cite these outputs with diagnostic-only language.",
            ]
        ),
        encoding="utf-8",
    )


def write_completion_report(
    df: pd.DataFrame,
    meta: pd.DataFrame,
    summary: pd.DataFrame,
    boot: pd.DataFrame,
    obs: pd.DataFrame,
) -> None:
    lasso = summary[(summary["model"] == "Lasso alpha1") & (summary["weighting"] == "campaign_balanced")].copy()
    lasso = lasso.sort_values("global_R2", ascending=False)
    report = [
        "# R12-R15 Mechanism Observability Completion Report",
        "",
        "## What was completed",
        "",
        "- R12: A main-text mechanism metadata table was generated from PEER official-property and XML fields.",
        "- R14: A diagnostic-only upper-bound LOGO analysis compared pre-test features against feature sets augmented with official failure class and XML damage flags.",
        "- R15: A campaign-level mechanism-observability score was computed and combined with transfer-error and transfer-risk diagnostics.",
        "- R16: A conservative validation-unit literature matrix v2 was generated with verification status kept explicit.",
        "",
        "## Key quantitative results",
        "",
        f"- Valid audit set: {df.shape[0]} specimens across {df['source_group'].nunique()} source domains.",
        f"- Official failure-code coverage: {int(df['has_official_failure_code'].sum())}/{df.shape[0]}.",
        f"- XML damage-block coverage: {int(df['has_xml_damage_block'].sum())}/{df.shape[0]}.",
        f"- Positive XML damage-event observations: {int(df['any_damage_observation'].sum())}/{df.shape[0]}.",
        f"- Force-displacement link coverage: {int(df['has_force_displacement_link'].sum())}/{df.shape[0]}.",
        f"- XML comment coverage: {int(df['has_xml_comment'].sum())}/{df.shape[0]}.",
        "",
        "### Campaign-balanced diagnostic LOGO",
        "",
        lasso[
            [
                "feature_set",
                "global_R2",
                "global_MAE",
                "global_bias",
                "median_campaign_MAE",
                "diagnostic_status",
            ]
        ].to_markdown(index=False, floatfmt=".3f"),
        "",
        "### Bootstrap diagnostics",
        "",
        boot.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Interpretation",
        "",
        "Mechanism information is not absent; it is partially observable and unevenly reported. The current PEER/NISEE metadata support a stronger mechanism audit than proxy labels alone, but post-test labels cannot be used as deployable predictors and do not eliminate the source-domain transfer problem. The paper should therefore frame these fields as diagnostic upper bounds and database-design evidence.",
    ]
    (PROJECT_DIR / "R12_R15_MECHANISM_OBSERVABILITY_COMPLETION_REPORT.md").write_text(
        "\n".join(report), encoding="utf-8"
    )


def main() -> None:
    df = load_data()
    feature_sets = build_feature_sets(df)
    pred, campaign, summary = run_logo(df, feature_sets)
    boot = source_bootstrap(pred)
    meta = make_metadata_table(df)
    obs = observability_by_campaign(df)
    assoc = observability_associations(obs)
    lit = make_r16_matrix()

    OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    meta.to_csv(OUT_RESULTS / "r12_mechanism_metadata_maintext_table.csv", index=False)
    pred.to_csv(OUT_RESULTS / "r14_mechanism_label_upper_bound_oof_predictions.csv", index=False)
    campaign.to_csv(OUT_RESULTS / "r14_mechanism_label_upper_bound_campaign_metrics.csv", index=False)
    summary.to_csv(OUT_RESULTS / "r14_mechanism_label_upper_bound_global_metrics.csv", index=False)
    boot.to_csv(OUT_RESULTS / "r14_mechanism_label_upper_bound_source_bootstrap.csv", index=False)
    obs.to_csv(OUT_RESULTS / "r15_mechanism_observability_by_campaign.csv", index=False)
    assoc.to_csv(OUT_RESULTS / "r15_observability_transfer_association.csv", index=False)
    lit.to_csv(OUT_RESULTS / "r16_validation_unit_literature_matrix_v2.csv", index=False)

    plot_figure(summary, obs, meta)
    write_round_files(df, meta, summary, boot, obs)
    write_completion_report(df, meta, summary, boot, obs)

    print("R12-R15 mechanism-observability diagnostics complete.")
    print(f"Valid specimens: {df.shape[0]}")
    print(f"Source domains: {df['source_group'].nunique()}")
    print(summary[summary["model"].eq("Lasso alpha1")].to_string(index=False))


if __name__ == "__main__":
    main()
