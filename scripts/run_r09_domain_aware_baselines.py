"""R09 domain-aware baseline check.

Question: does equal campaign weighting improve LOGO transfer compared with
ordinary specimen weighting for simple linear learners?

This is a deliberately small baseline, not a new model zoo. It tests whether
source imbalance alone explains the fragile transfer observed in the manuscript.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_DIR / "data" / "processed" / "rc_ml_dataset.csv"
LOGO_FILE = PROJECT_DIR / "results" / "r05_logo_campaign_transfer_map.csv"
OUT_DIR = PROJECT_DIR / "results"
FOCUS_MODEL = "Lasso alpha1 + all"


def load_primary_dataset() -> pd.DataFrame:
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
    for col in numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    area = df["B_mm"] * df["H_mm"]
    with np.errstate(divide="ignore", invalid="ignore"):
        df["phys_axial_ratio"] = (df["axial_load_kN"] * 1000.0) / (area * df["fc_MPa"])
        df["phys_confinement"] = df["rho_trans"] * df["fy_long_MPa"] / df["fc_MPa"]
    df["phys_shear_span"] = df["L_over_h"]
    missing_span = df["phys_shear_span"].isna()
    if missing_span.any():
        df.loc[missing_span, "phys_shear_span"] = (
            df.loc[missing_span, "L_mm"] / df.loc[missing_span, "H_mm"]
        )
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df = df.dropna(subset=["source_group", "ductility_estimate"]).copy()

    logo = pd.read_csv(LOGO_FILE)
    groups = sorted(
        logo.loc[logo["model"] == FOCUS_MODEL, "held_out_campaign"].dropna().unique()
    )
    return df.loc[df["source_group"].isin(groups)].copy()


def feature_columns(df: pd.DataFrame) -> list[str]:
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
    return [col for col in cols if col in df.columns]


def campaign_balanced_weights(groups: pd.Series) -> np.ndarray:
    counts = groups.value_counts()
    n = len(groups)
    g = counts.shape[0]
    weights = groups.map(lambda x: n / (g * counts.loc[x])).to_numpy(dtype=float)
    return weights


def make_model(model_name: str) -> Pipeline:
    if model_name.startswith("Lasso"):
        estimator = Lasso(alpha=1.0, max_iter=50000, random_state=20260602)
    elif model_name.startswith("Ridge"):
        estimator = Ridge(alpha=10.0)
    else:
        raise ValueError(model_name)
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("estimator", estimator),
        ]
    )


def run_logo(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    configs = [
        ("Lasso alpha1 + all", "specimen_weighted", False),
        ("Lasso alpha1 + all", "campaign_balanced", True),
        ("Ridge alpha10 + all", "specimen_weighted", False),
        ("Ridge alpha10 + all", "campaign_balanced", True),
    ]
    pred_rows = []
    camp_rows = []
    for model_name, weighting, balanced in configs:
        for held_out in sorted(df["source_group"].unique()):
            train = df[df["source_group"] != held_out].copy()
            test = df[df["source_group"] == held_out].copy()
            pipe = make_model(model_name)
            fit_kwargs = {}
            if balanced:
                fit_kwargs["estimator__sample_weight"] = campaign_balanced_weights(
                    train["source_group"]
                )
            pipe.fit(train[features], train["ductility_estimate"], **fit_kwargs)
            pred = pipe.predict(test[features])
            y = test["ductility_estimate"].to_numpy(dtype=float)
            for row, p, yy in zip(test.to_dict("records"), pred, y):
                pred_rows.append(
                    {
                        "filename": row.get("filename", ""),
                        "source_group": held_out,
                        "model": model_name,
                        "weighting": weighting,
                        "ductility_estimate": yy,
                        "prediction": float(p),
                        "residual": float(yy - p),
                    }
                )
            camp_rows.append(
                {
                    "held_out_campaign": held_out,
                    "model": model_name,
                    "weighting": weighting,
                    "n": int(len(test)),
                    "R2": float(r2_score(y, pred)),
                    "RMSE": float(mean_squared_error(y, pred) ** 0.5),
                    "MAE": float(mean_absolute_error(y, pred)),
                    "bias": float(np.mean(pred - y)),
                }
            )
    return pd.DataFrame(pred_rows), pd.DataFrame(camp_rows)


def summarize(pred: pd.DataFrame, campaign: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, weighting), sub in pred.groupby(["model", "weighting"]):
        y = sub["ductility_estimate"].to_numpy(dtype=float)
        p = sub["prediction"].to_numpy(dtype=float)
        camp = campaign[(campaign["model"] == model) & (campaign["weighting"] == weighting)]
        rows.append(
            {
                "model": model,
                "weighting": weighting,
                "global_R2": float(r2_score(y, p)),
                "global_RMSE": float(mean_squared_error(y, p) ** 0.5),
                "global_MAE": float(mean_absolute_error(y, p)),
                "global_bias": float(np.mean(p - y)),
                "median_campaign_MAE": float(camp["MAE"].median()),
                "max_campaign_MAE": float(camp["MAE"].max()),
            }
        )
    out = pd.DataFrame(rows).sort_values(["model", "weighting"])

    deltas = []
    for model in out["model"].unique():
        wide = out[out["model"] == model].set_index("weighting")
        if {"campaign_balanced", "specimen_weighted"}.issubset(wide.index):
            deltas.append(
                {
                    "model": model,
                    "delta_global_R2_balanced_minus_specimen": float(
                        wide.loc["campaign_balanced", "global_R2"]
                        - wide.loc["specimen_weighted", "global_R2"]
                    ),
                    "delta_global_MAE_balanced_minus_specimen": float(
                        wide.loc["campaign_balanced", "global_MAE"]
                        - wide.loc["specimen_weighted", "global_MAE"]
                    ),
                    "delta_median_campaign_MAE_balanced_minus_specimen": float(
                        wide.loc["campaign_balanced", "median_campaign_MAE"]
                        - wide.loc["specimen_weighted", "median_campaign_MAE"]
                    ),
                }
            )
    return out, pd.DataFrame(deltas)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    df = load_primary_dataset()
    features = feature_columns(df)
    pred, campaign = run_logo(df, features)
    summary, deltas = summarize(pred, campaign)
    pred.to_csv(OUT_DIR / "r09_domain_balanced_oof_predictions.csv", index=False)
    campaign.to_csv(OUT_DIR / "r09_domain_balanced_campaign_metrics.csv", index=False)
    summary.to_csv(OUT_DIR / "r09_domain_balanced_global_metrics.csv", index=False)
    deltas.to_csv(OUT_DIR / "r09_domain_balanced_deltas.csv", index=False)
    print("R09 domain-aware baseline check completed.")
    print(f"Campaigns: {df['source_group'].nunique()}, specimens: {df.shape[0]}")
    print(summary.to_string(index=False))
    print(deltas.to_string(index=False))


if __name__ == "__main__":
    main()
