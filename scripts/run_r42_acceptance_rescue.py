"""R42 bounded-deployment analyses for RC-column ductility screening.

This script converts three common submission-stage validation concerns into
reproducible, bounded evidence:

1. Expanded evidence chain: promote the verified 111-specimen / 19-source
   expansion to the primary analysis chain and re-establish the
   random-vs-grouped-vs-LOGO headline contrast at the expanded scale.
2. Bounded screening deliverable: report a closed-form sparse linear ductility
   screening model with a group-conformal conservative lower bound and an
   explicit applicability-domain gate, with empirical coverage audits.
3. Post-specification external-domain test: evaluate the model specification
   frozen on the 79/16 primary chain against the 32 rows from three source
   families acquired afterwards under the same pre-specified target rule.

All outputs are written to results/r42_*.csv. No figures here; figure scripts
read the CSVs so every plotted number has a file-backed provenance.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline

PROJECT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT / "scripts"
RESULTS = PROJECT / "results"
PROCESSED = PROJECT / "data" / "processed"

SEED = 20260611
ALPHAS = [0.10, 0.25]
TARGET = "ductility_estimate"
GROUP = "source_group"
ROLE = "r30_dataset_role"
PRIMARY_ROLE = "primary_R26_79"
EXPANSION_ROLE = "verified_public_expansion"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


r10 = load_module("r10_r42", SCRIPTS / "run_r10_r40_r41_official_expansion_failure_labels.py")


def make_naive_gbdt() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("estimator", HistGradientBoostingRegressor(random_state=SEED)),
        ]
    )


def overall_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    excess = p - y
    pos = excess[excess > 0]
    return {
        "R2": float(r2_score(y, p)),
        "RMSE": float(mean_squared_error(y, p) ** 0.5),
        "MAE": float(mean_absolute_error(y, p)),
        "bias": float(np.mean(p - y)),
        "unsafe_overprediction_rate": float(np.mean(p > y)),
        "unsafe_rate_tol05": float(np.mean(p > y + 0.5)),
        "mean_positive_excess": float(pos.mean()) if pos.size else 0.0,
        "p90_positive_excess": float(np.quantile(pos, 0.9)) if pos.size else 0.0,
        "n": int(len(y)),
    }


def fit_predict(model_name: str, balanced: bool, train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> np.ndarray:
    if model_name == "HistGBDT naive":
        pipe = make_naive_gbdt()
        fit_kwargs = {}
    else:
        pipe = r10.make_model(model_name)
        fit_kwargs = {}
        if balanced and r10.supports_sample_weight(model_name):
            fit_kwargs["estimator__sample_weight"] = r10.campaign_balanced_weights(train[GROUP])
    pipe.fit(train[features], train[TARGET], **fit_kwargs)
    return np.asarray(pipe.predict(test[features]), dtype=float)


MODEL_CONFIGS = [
    ("Dummy mean", False),
    ("Dummy mean", True),
    ("Lasso alpha1", False),
    ("Lasso alpha1", True),
    ("Ridge alpha10", True),
    ("ElasticNet alpha0.5", True),
    ("HistGBDT regularized", True),
    ("HistGBDT naive", False),
]


def weighting_label(balanced: bool) -> str:
    return "campaign_balanced" if balanced else "specimen_weighted"


# ---------------------------------------------------------------- part 1
def headline_contrast(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Random K-fold vs grouped K-fold vs LOGO on the expanded 111/19 set."""
    rng_kfold = KFold(n_splits=5, shuffle=True, random_state=SEED)
    group_kfold = GroupKFold(n_splits=5)
    groups = df[GROUP].to_numpy()
    rows = []
    for model_name, balanced in MODEL_CONFIGS:
        for protocol, splitter in [
            ("random_kfold", rng_kfold.split(df)),
            ("grouped_kfold", group_kfold.split(df, groups=groups)),
        ]:
            oof = np.full(len(df), np.nan)
            for tr_idx, te_idx in splitter:
                train, test = df.iloc[tr_idx], df.iloc[te_idx]
                oof[te_idx] = fit_predict(model_name, balanced, train, test, features)
            rows.append(
                {
                    "protocol": protocol,
                    "model": model_name,
                    "weighting": weighting_label(balanced),
                    **overall_metrics(df[TARGET].to_numpy(float), oof),
                }
            )
        # LOGO
        oof = np.full(len(df), np.nan)
        for campaign in sorted(df[GROUP].unique()):
            mask = (df[GROUP] == campaign).to_numpy()
            oof[mask] = fit_predict(model_name, balanced, df[~mask], df[mask], features)
        rows.append(
            {
                "protocol": "logo",
                "model": model_name,
                "weighting": weighting_label(balanced),
                **overall_metrics(df[TARGET].to_numpy(float), oof),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- part 2
def post_freeze_external_test(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train on the frozen 79/16 primary chain, test on the 32 post-freeze rows."""
    primary = df[df[ROLE] == PRIMARY_ROLE].copy()
    external = df[df[ROLE] == EXPANSION_ROLE].copy()
    summary_rows, family_rows, pred_rows = [], [], []
    for model_name, balanced in MODEL_CONFIGS:
        pred = fit_predict(model_name, balanced, primary, external, features)
        y = external[TARGET].to_numpy(float)
        summary_rows.append(
            {
                "model": model_name,
                "weighting": weighting_label(balanced),
                "train_n": len(primary),
                "train_sources": primary[GROUP].nunique(),
                "test_n": len(external),
                "test_sources": external[GROUP].nunique(),
                **overall_metrics(y, pred),
            }
        )
        for fam, sub_idx in external.groupby(GROUP).groups.items():
            sub = external.loc[sub_idx]
            yp = pred[external.index.get_indexer(sub_idx)]
            family_rows.append(
                {
                    "model": model_name,
                    "weighting": weighting_label(balanced),
                    "external_family": fam,
                    **overall_metrics(sub[TARGET].to_numpy(float), yp),
                }
            )
        for (_, row), p in zip(external.iterrows(), pred):
            pred_rows.append(
                {
                    "model": model_name,
                    "weighting": weighting_label(balanced),
                    "external_family": row[GROUP],
                    "specimen_ref": row.get("specimen_ref", ""),
                    "observed": float(row[TARGET]),
                    "predicted": float(p),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(family_rows), pd.DataFrame(pred_rows)


# ---------------------------------------------------------------- part 3
def logo_oof(df: pd.DataFrame, features: list[str], model_name: str, balanced: bool) -> pd.DataFrame:
    """Per-specimen LOGO out-of-fold predictions for one model config."""
    rows = []
    for campaign in sorted(df[GROUP].unique()):
        mask = (df[GROUP] == campaign).to_numpy()
        pred = fit_predict(model_name, balanced, df[~mask], df[mask], features)
        sub = df[mask]
        for (_, row), p in zip(sub.iterrows(), pred):
            rows.append(
                {
                    GROUP: campaign,
                    "observed": float(row[TARGET]),
                    "predicted": float(p),
                    "overprediction_score": float(p - row[TARGET]),
                }
            )
    return pd.DataFrame(rows)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample conservative (1-alpha) quantile: ceil((n+1)(1-alpha))-th order stat."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    k = min(k, n)
    return float(np.sort(scores)[k - 1])


def conformal_bounds(df: pd.DataFrame, features: list[str], model_name: str, balanced: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group-aware split-conformal conservative lower bound, audited by outer LOGO.

    Outer loop: hold out one campaign as the deployment target.
    Inner loop: LOGO on the remaining campaigns gives calibration
    overprediction scores; two calibration variants are reported:
    specimen-level scores and campaign-level scores (per-campaign maximum,
    which preserves group-level exchangeability).
    """
    coverage_rows, detail_rows = [], []
    campaigns = sorted(df[GROUP].unique())
    for held in campaigns:
        mask = (df[GROUP] == held).to_numpy()
        train, test = df[~mask], df[mask]
        inner = logo_oof(train, features, model_name, balanced)
        pred = fit_predict(model_name, balanced, train, test, features)
        y = test[TARGET].to_numpy(float)
        for alpha in ALPHAS:
            q_spec = conformal_quantile(inner["overprediction_score"].to_numpy(), alpha)
            camp_scores = inner.groupby(GROUP)["overprediction_score"].max().to_numpy()
            q_camp = conformal_quantile(camp_scores, alpha)
            for variant, q in [("specimen_level", q_spec), ("campaign_level_max", q_camp)]:
                lower = pred - q
                covered = y >= lower
                coverage_rows.append(
                    {
                        "held_out_campaign": held,
                        "model": model_name,
                        "weighting": weighting_label(balanced),
                        "alpha": alpha,
                        "calibration_variant": variant,
                        "margin_q": q,
                        "n": int(len(y)),
                        "covered_fraction": float(np.mean(covered)),
                        "all_covered": bool(np.all(covered)),
                    }
                )
                if variant == "specimen_level":
                    for yy, pp, ll in zip(y, pred, lower):
                        detail_rows.append(
                            {
                                "held_out_campaign": held,
                                "alpha": alpha,
                                "observed": float(yy),
                                "predicted": float(pp),
                                "lower_bound": float(ll),
                                "covered": bool(yy >= ll),
                            }
                        )
    return pd.DataFrame(coverage_rows), pd.DataFrame(detail_rows)


def conformal_external(df: pd.DataFrame, features: list[str], model_name: str, balanced: bool) -> pd.DataFrame:
    """Post-freeze conformal audit: calibrate on 79/16 LOGO, test on 32 external rows."""
    primary = df[df[ROLE] == PRIMARY_ROLE].copy()
    external = df[df[ROLE] == EXPANSION_ROLE].copy()
    inner = logo_oof(primary, features, model_name, balanced)
    pred = fit_predict(model_name, balanced, primary, external, features)
    y = external[TARGET].to_numpy(float)
    rows = []
    for alpha in ALPHAS:
        q_spec = conformal_quantile(inner["overprediction_score"].to_numpy(), alpha)
        camp_scores = inner.groupby(GROUP)["overprediction_score"].max().to_numpy()
        q_camp = conformal_quantile(camp_scores, alpha)
        for variant, q in [("specimen_level", q_spec), ("campaign_level_max", q_camp)]:
            lower = pred - q
            rows.append(
                {
                    "model": model_name,
                    "weighting": weighting_label(balanced),
                    "alpha": alpha,
                    "calibration_variant": variant,
                    "margin_q": q,
                    "n_external": int(len(y)),
                    "covered_fraction": float(np.mean(y >= lower)),
                    "per_family_coverage": json.dumps(
                        {
                            fam: float(np.mean(sub[TARGET].to_numpy(float) >= (pred[external.index.get_indexer(idx)] - q)))
                            for fam, idx in external.groupby(GROUP).groups.items()
                            for sub in [external.loc[idx]]
                        }
                    ),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- part 4
def applicability_gate(df: pd.DataFrame, features: list[str], model_name: str, balanced: bool) -> tuple[pd.DataFrame, dict]:
    """Nearest-source mechanical distance gate and its relation to LOGO error."""
    cent = df.groupby(GROUP)[features].mean()
    imput = cent.fillna(cent.mean())
    z = (imput - imput.mean()) / imput.std(ddof=0).replace(0, 1.0)
    campaigns = list(z.index)
    dist = pd.DataFrame(
        np.linalg.norm(z.to_numpy()[:, None, :] - z.to_numpy()[None, :, :], axis=2),
        index=campaigns,
        columns=campaigns,
    )
    oof = logo_oof(df, features, model_name, balanced)
    camp_err = oof.groupby(GROUP).apply(
        lambda s: pd.Series(
            {
                "MAE": float(np.mean(np.abs(s["observed"] - s["predicted"]))),
                "bias": float(np.mean(s["predicted"] - s["observed"])),
                "n": int(len(s)),
            }
        ),
        include_groups=False,
    )
    rows = []
    for c in campaigns:
        others = [x for x in campaigns if x != c]
        nearest = float(dist.loc[c, others].min())
        rows.append(
            {
                GROUP: c,
                "nearest_source_distance": nearest,
                "logo_MAE": float(camp_err.loc[c, "MAE"]),
                "logo_bias": float(camp_err.loc[c, "bias"]),
                "n": int(camp_err.loc[c, "n"]),
            }
        )
    gate = pd.DataFrame(rows)
    threshold = float(gate["nearest_source_distance"].quantile(0.90))
    gate["outside_gate"] = gate["nearest_source_distance"] > threshold
    inside = gate[~gate["outside_gate"]]
    outside = gate[gate["outside_gate"]]
    summary = {
        "gate_threshold_p90": threshold,
        "inside_campaigns": int(len(inside)),
        "outside_campaigns": int(len(outside)),
        "inside_median_MAE": float(inside["logo_MAE"].median()),
        "outside_median_MAE": float(outside["logo_MAE"].median()) if len(outside) else float("nan"),
        "spearman_distance_vs_MAE": float(gate["nearest_source_distance"].corr(gate["logo_MAE"], method="spearman")),
    }
    return gate, summary


# ---------------------------------------------------------------- part 5
def paired_source_bootstrap(df: pd.DataFrame, features: list[str], model_name: str, balanced: bool, n_boot: int = 2000) -> dict:
    """Campaign-resampled paired bootstrap of model vs dummy on LOGO OOF predictions."""
    oof_model = logo_oof(df, features, model_name, balanced)
    oof_dummy = logo_oof(df, features, "Dummy mean", balanced)
    rng = np.random.default_rng(SEED)
    campaigns = sorted(df[GROUP].unique())
    by_campaign_m = {c: g for c, g in oof_model.groupby(GROUP)}
    by_campaign_d = {c: g for c, g in oof_dummy.groupby(GROUP)}
    d_r2, d_mae, m_r2, m_mae = [], [], [], []
    for _ in range(n_boot):
        sample = rng.choice(campaigns, size=len(campaigns), replace=True)
        ym = pd.concat([by_campaign_m[c] for c in sample], ignore_index=True)
        yd = pd.concat([by_campaign_d[c] for c in sample], ignore_index=True)
        if ym["observed"].nunique() < 2:
            continue
        r2_m = r2_score(ym["observed"], ym["predicted"])
        r2_d = r2_score(yd["observed"], yd["predicted"])
        mae_m = mean_absolute_error(ym["observed"], ym["predicted"])
        mae_d = mean_absolute_error(yd["observed"], yd["predicted"])
        m_r2.append(r2_m)
        m_mae.append(mae_m)
        d_r2.append(r2_m - r2_d)
        d_mae.append(mae_m - mae_d)
    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {
        "model": model_name,
        "weighting": weighting_label(balanced),
        "n_boot_effective": len(d_r2),
        "model_R2_mean": float(np.mean(m_r2)),
        "model_R2_CI95": ci(m_r2),
        "model_MAE_mean": float(np.mean(m_mae)),
        "model_MAE_CI95": ci(m_mae),
        "delta_R2_vs_dummy_mean": float(np.mean(d_r2)),
        "delta_R2_vs_dummy_CI95": ci(d_r2),
        "delta_MAE_vs_dummy_mean": float(np.mean(d_mae)),
        "delta_MAE_vs_dummy_CI95": ci(d_mae),
    }


# ---------------------------------------------------------------- part 6
def deployable_equation(df: pd.DataFrame, features: list[str], model_name: str = "Lasso alpha1") -> pd.DataFrame:
    """Fit the final campaign-balanced sparse model on all 111 rows; export the
    closed-form standardized linear equation (the deployable screening model)."""
    pipe = r10.make_model(model_name)
    w = r10.campaign_balanced_weights(df[GROUP])
    pipe.fit(df[features], df[TARGET], estimator__sample_weight=w)
    scaler = pipe.named_steps["scaler"]
    est = pipe.named_steps["estimator"]
    rows = [
        {
            "term": "intercept",
            "coefficient_standardized": float(est.intercept_),
            "feature_mean": np.nan,
            "feature_scale": np.nan,
        }
    ]
    for f, c, m, s in zip(features, est.coef_, scaler.mean_, scaler.scale_):
        rows.append(
            {
                "term": f,
                "coefficient_standardized": float(c),
                "feature_mean": float(m),
                "feature_scale": float(s),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(PROCESSED / "rc_ml_dataset_r30_verified_public_expansion_robust.csv")
    df = df.dropna(subset=[TARGET, GROUP]).reset_index(drop=True)
    features = r10.feature_columns(df)
    print(f"dataset: {len(df)} rows, {df[GROUP].nunique()} sources, {len(features)} features")

    print("part 1: headline protocol contrast on expanded set ...")
    headline = headline_contrast(df, features)
    headline.to_csv(RESULTS / "r42_headline_protocol_contrast_111_19.csv", index=False)

    print("part 2: post-freeze external-domain test ...")
    ext_sum, ext_fam, ext_pred = post_freeze_external_test(df, features)
    ext_sum.to_csv(RESULTS / "r42_post_freeze_external_summary.csv", index=False)
    ext_fam.to_csv(RESULTS / "r42_post_freeze_external_by_family.csv", index=False)
    ext_pred.to_csv(RESULTS / "r42_post_freeze_external_predictions.csv", index=False)

    print("part 3: group-conformal conservative bounds (LOGO audit) ...")
    for model_name, tag in [("ElasticNet alpha0.5", "elasticnet"), ("Lasso alpha1", "lasso")]:
        cov, cov_detail = conformal_bounds(df, features, model_name, True)
        cov.to_csv(RESULTS / f"r42_conformal_logo_coverage_{tag}.csv", index=False)
        cov_detail.to_csv(RESULTS / f"r42_conformal_logo_detail_{tag}.csv", index=False)
        cov_ext = conformal_external(df, features, model_name, True)
        cov_ext.to_csv(RESULTS / f"r42_conformal_external_coverage_{tag}.csv", index=False)

    print("part 4: applicability-domain gate ...")
    gate, gate_summary = applicability_gate(df, features, "ElasticNet alpha0.5", True)
    gate.to_csv(RESULTS / "r42_applicability_gate_campaigns.csv", index=False)

    print("part 5: paired source bootstrap on expanded set ...")
    boots = [
        paired_source_bootstrap(df, features, "ElasticNet alpha0.5", True),
        paired_source_bootstrap(df, features, "Lasso alpha1", True),
    ]

    print("part 6: deployable closed-form equation ...")
    eq = deployable_equation(df, features, "Lasso alpha1")
    eq.to_csv(RESULTS / "r42_deployable_lasso_equation.csv", index=False)
    eq_en = deployable_equation(df, features, "ElasticNet alpha0.5")
    eq_en.to_csv(RESULTS / "r42_deployable_elasticnet_equation.csv", index=False)

    summary = {
        "date": "2026-06-11",
        "dataset_rows": int(len(df)),
        "dataset_sources": int(df[GROUP].nunique()),
        "applicability_gate": gate_summary,
        "paired_bootstrap": boots,
    }
    (RESULTS / "r42_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
