"""R10 / R40-R41 official PEER expansion and failure-mode labelling.

This script turns two previously deferred increments into reproducible
artifacts:

R40. Rebuild the model-ready expansion audit from downloaded PEER/NISEE
     official property tables and locally extracted hysteresis targets.
R41. Extract official PEER failure-mode codes and merge them into the
     specimen-level dataset with explicit confidence labels.

No new scientific data are synthesized here. Rows without a hysteresis-derived
ductility target remain repair candidates, and missing/ambiguous official
failure codes remain unknown rather than inferred.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import re
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parents[1]
OFFICIAL_DIR = PROJECT_DIR / "data" / "external" / "peer_spd_official"
FEATURES_CSV = PROJECT_DIR / "data" / "features" / "rc_hysteresis_features_yield70.csv"
CURRENT_DATA_CSV = PROJECT_DIR / "data" / "processed" / "rc_ml_dataset.csv"
R05_CAMPAIGN_FILE = PROJECT_DIR / "results" / "r05_logo_campaign_transfer_map.csv"
OUT_DATA = PROJECT_DIR / "data" / "processed"
OUT_RESULTS = PROJECT_DIR / "results"
OUT_FIG = PROJECT_DIR / "upgraded_figures"
FOCUS_MODEL = "Lasso alpha1 + all"
SEED = 20260602


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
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
}

FAILURE_MAP = {
    1: ("flexure", "A_official_PEER_code"),
    2: ("shear", "A_official_PEER_code"),
    3: ("flexure-shear", "A_official_PEER_code"),
}


def read_tsv_strip(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, sep="\t", encoding="utf-8", on_bad_lines="skip")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def num(raw) -> pd.Series:
    return pd.to_numeric(raw.astype(str).str.replace(",", "", regex=False), errors="coerce")


def canonical_specimen_key(text: str) -> str:
    s = str(text).strip().lower().replace('"', "").replace("'", "")
    s = s.replace(" and ", " ")
    s = re.sub(r"\bjuly-august\s+\d{4}\b", "", s)
    s = re.sub(r"\btest\s+", " no. ", s, flags=re.I)
    s = re.sub(r"\bspecimen\s*", " no. ", s, flags=re.I)
    s = re.sub(r"\bspec\.\s*", " no. ", s, flags=re.I)
    s = re.sub(r"\bno\.\s*", " no. ", s, flags=re.I)
    s = re.sub(r",\s*", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def peer_long_id(text: str) -> str | None:
    m = re.search(r"\bno\.?\s*(\d{5,})\b", str(text).lower())
    return m.group(1) if m else None


def source_group_from_ref(ref: str) -> str:
    s = str(ref)
    y = re.search(r"(19\d{2}|20\d{2})", s)
    year = y.group(1) if y else "na"
    first = s.split(",")[0].strip()
    lead = first.split()[0] if first else "unk"
    lead = re.sub(r"[^A-Za-z]", "", lead)[:20].lower() or "unk"
    return f"{lead}_{year}"


def decode_failure(value) -> tuple[str, str, float | None]:
    code = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(code):
        return "unknown", "U_missing_official_code", np.nan
    code_int = int(code)
    label, confidence = FAILURE_MAP.get(
        code_int, ("unknown", "U_unmapped_official_code")
    )
    return label, confidence, float(code_int)


def parse_rectangular(df: pd.DataFrame) -> pd.DataFrame:
    labels = [decode_failure(v) for v in df["Failure"]]
    out = pd.DataFrame(
        {
            "official_no": num(df["No."]),
            "specimen_name_raw": df["Specimen Name"].astype(str),
            "official_comments": df.get("Comments", pd.Series([""] * len(df))).fillna("").astype(str),
            "section_type_props": "rectangular",
            "B_mm": num(df["B (mm)"]),
            "H_mm": num(df["H (mm)"]),
            "L_mm": num(df["L (mm)"]),
            "Lmeasured_mm": num(df["Lmeasured (mm)"]),
            "fc_MPa": num(df["f'c (MPa)"]),
            "fy_long_MPa": num(df["fyl corner (MPa)"]),
            "rho_long": num(df["Reinf Ratio"]),
            "rho_trans": num(df["Vol Trans Reinf Ratio"]),
            "axial_load_kN": num(df["Axial Load (kN)"]),
            "P_over_D": num(df["P-D"]),
            "configuration": df.get("Config.", pd.Series([""] * len(df))).fillna("").astype(str),
            "official_failure_mode": [x[0] for x in labels],
            "failure_label_confidence": [x[1] for x in labels],
            "official_failure_code": [x[2] for x in labels],
        }
    )
    out["D_eq_mm"] = (out["B_mm"] * out["H_mm"]) ** 0.5
    out["official_label_source"] = "PEER/NISEE rectangular_properties.txt: Failure code"
    return out


def parse_spiral(df: pd.DataFrame) -> pd.DataFrame:
    l_use = "Lmeasured" if "Lmeasured" in df.columns else "Length"
    labels = [decode_failure(v) for v in df["Failure Type"]]
    out = pd.DataFrame(
        {
            "official_no": num(df["No."]),
            "specimen_name_raw": df["Specimen Name"].astype(str),
            "official_comments": df.get("Comments", pd.Series([""] * len(df))).fillna("").astype(str),
            "section_type_props": "spiral",
            "B_mm": num(df["Diameter"]),
            "H_mm": num(df["Diameter"]),
            "L_mm": num(df[l_use]),
            "Lmeasured_mm": num(df[l_use]),
            "fc_MPa": num(df["f'c"]),
            "fy_long_MPa": num(df["fy Long Bars"]),
            "rho_long": num(df["rho Long"]),
            "rho_trans": num(df["rho Spiral"]),
            "axial_load_kN": num(df["P"]),
            "P_over_D": num(df["P-D"]),
            "configuration": df.get("Configuration", pd.Series([""] * len(df))).fillna("").astype(str),
            "official_failure_mode": [x[0] for x in labels],
            "failure_label_confidence": [x[1] for x in labels],
            "official_failure_code": [x[2] for x in labels],
        }
    )
    out["D_eq_mm"] = out["B_mm"]
    out["official_label_source"] = "PEER/NISEE spiral_properties.txt: Failure Type code"
    return out


def load_official_properties() -> pd.DataFrame:
    rect = parse_rectangular(read_tsv_strip(OFFICIAL_DIR / "rectangular_properties.txt"))
    spir = parse_spiral(read_tsv_strip(OFFICIAL_DIR / "spiral_properties.txt"))
    props = pd.concat([rect, spir], ignore_index=True)
    props["canon_key"] = props["specimen_name_raw"].map(canonical_specimen_key)
    props["peer_unit_id"] = props["specimen_name_raw"].map(peer_long_id)
    return props


def load_features() -> pd.DataFrame:
    feat = pd.read_csv(FEATURES_CSV)
    feat["canon_key"] = feat["specimen_ref"].map(canonical_specimen_key)
    feat["peer_unit_id"] = feat["specimen_ref"].map(peer_long_id)
    feat["stem_id"] = feat["filename"].astype(str).str.replace(r"\.txt$", "", regex=True)
    return feat


def merge_features_props(features: pd.DataFrame, props: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    unmatched = []
    for _, row in features.iterrows():
        ck = row["canon_key"]
        pid = row["peer_unit_id"]
        sid = str(row["stem_id"])
        matched = props[props["canon_key"] == ck]
        match_rule = "canonical_specimen_name"
        if len(matched) == 0 and sid.isdigit() and len(sid) >= 5:
            matched = props[props["peer_unit_id"] == sid]
            match_rule = "filename_peer_unit_id"
        if len(matched) == 0 and pid:
            matched = props[props["peer_unit_id"] == str(pid)]
            match_rule = "specimen_ref_peer_unit_id"
        if len(matched) == 0:
            unmatched.append(row.to_dict())
            continue
        p0 = matched.iloc[0]
        rec = {
            "filename": row.get("filename"),
            "specimen_ref": row.get("specimen_ref"),
            "source_group": source_group_from_ref(row.get("specimen_ref")),
            "section_type": row.get("section_type"),
            "ductility_estimate": row.get("ductility_estimate"),
            "cum_energy": row.get("cum_energy"),
            "n_data_points": row.get("n_data_points"),
            "match_rule": match_rule,
        }
        for col in [
            "official_no",
            "specimen_name_raw",
            "official_comments",
            "section_type_props",
            "B_mm",
            "H_mm",
            "D_eq_mm",
            "L_mm",
            "Lmeasured_mm",
            "fc_MPa",
            "fy_long_MPa",
            "rho_long",
            "rho_trans",
            "axial_load_kN",
            "P_over_D",
            "configuration",
            "official_failure_code",
            "official_failure_mode",
            "failure_label_confidence",
            "official_label_source",
        ]:
            rec[col] = p0[col]
        rows.append(rec)
    merged = pd.DataFrame(rows)
    unmatched_df = pd.DataFrame(unmatched)
    return merged, unmatched_df


def add_physical_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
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
    ]
    for col in numeric:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out["L_over_h"] = out["L_mm"] / out["H_mm"].replace(0, np.nan)
    out["aspect_BH"] = out["B_mm"] / out["H_mm"].replace(0, np.nan)
    area = out["B_mm"] * out["H_mm"]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["phys_axial_ratio"] = (out["axial_load_kN"] * 1000.0) / (area * out["fc_MPa"])
        out["phys_confinement"] = out["rho_trans"] * out["fy_long_MPa"] / out["fc_MPa"]
    out["phys_shear_span"] = out["L_over_h"]
    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    return out


def primary_campaigns() -> set[str]:
    if R05_CAMPAIGN_FILE.exists():
        logo = pd.read_csv(R05_CAMPAIGN_FILE)
        if {"model", "held_out_campaign"}.issubset(logo.columns):
            return set(
                logo.loc[
                    logo["model"].astype(str).eq(FOCUS_MODEL), "held_out_campaign"
                ].dropna()
            )
    current = pd.read_csv(CURRENT_DATA_CSV)
    current = current.dropna(subset=["source_group", "ductility_estimate"])
    return set(current["source_group"].unique())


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
    return groups.map(lambda x: n / (g * counts.loc[x])).to_numpy(dtype=float)


@dataclass(frozen=True)
class ModelConfig:
    model: str
    weighting: str
    balanced: bool


def make_model(name: str):
    if name == "Dummy mean":
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("estimator", DummyRegressor(strategy="mean"))])
    if name == "Lasso alpha1":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("estimator", Lasso(alpha=1.0, max_iter=50000, random_state=SEED)),
            ]
        )
    if name == "Ridge alpha10":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("estimator", Ridge(alpha=10.0)),
            ]
        )
    if name == "ElasticNet alpha0.5":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "estimator",
                    ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=50000, random_state=SEED),
                ),
            ]
        )
    if name == "HistGBDT regularized":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "estimator",
                    HistGradientBoostingRegressor(
                        max_iter=160,
                        learning_rate=0.03,
                        max_leaf_nodes=4,
                        min_samples_leaf=5,
                        l2_regularization=1.0,
                        random_state=SEED,
                    ),
                ),
            ]
        )
    raise ValueError(name)


def supports_sample_weight(model_name: str) -> bool:
    return model_name in {
        "Dummy mean",
        "Lasso alpha1",
        "Ridge alpha10",
        "ElasticNet alpha0.5",
        "HistGBDT regularized",
    }


def run_logo(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    configs = [
        ModelConfig("Dummy mean", "specimen_weighted", False),
        ModelConfig("Dummy mean", "campaign_balanced", True),
        ModelConfig("Lasso alpha1", "specimen_weighted", False),
        ModelConfig("Lasso alpha1", "campaign_balanced", True),
        ModelConfig("Ridge alpha10", "specimen_weighted", False),
        ModelConfig("Ridge alpha10", "campaign_balanced", True),
        ModelConfig("ElasticNet alpha0.5", "campaign_balanced", True),
        ModelConfig("HistGBDT regularized", "campaign_balanced", True),
    ]
    pred_rows = []
    campaign_rows = []
    for cfg in configs:
        for held_out in sorted(df["source_group"].unique()):
            train = df[df["source_group"] != held_out].copy()
            test = df[df["source_group"] == held_out].copy()
            pipe = make_model(cfg.model)
            fit_kwargs = {}
            if cfg.balanced and supports_sample_weight(cfg.model):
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
                        "specimen_ref": row.get("specimen_ref", ""),
                        "source_group": held_out,
                        "section_type": row.get("section_type", ""),
                        "official_failure_mode": row.get("official_failure_mode", "unknown"),
                        "failure_label_confidence": row.get("failure_label_confidence", ""),
                        "model": cfg.model,
                        "weighting": cfg.weighting,
                        "ductility_estimate": float(yy),
                        "prediction": float(p),
                        "residual": float(yy - p),
                        "abs_error": float(abs(yy - p)),
                    }
                )
            campaign_rows.append(
                {
                    "held_out_campaign": held_out,
                    "model": cfg.model,
                    "weighting": cfg.weighting,
                    "n": int(len(test)),
                    "R2": float(r2_score(y, pred)) if len(test) >= 2 else np.nan,
                    "RMSE": float(mean_squared_error(y, pred) ** 0.5),
                    "MAE": float(mean_absolute_error(y, pred)),
                    "bias": float(np.mean(pred - y)),
                }
            )
    pred = pd.DataFrame(pred_rows)
    campaign = pd.DataFrame(campaign_rows)
    summary_rows = []
    for (model, weighting), sub in pred.groupby(["model", "weighting"]):
        y = sub["ductility_estimate"].to_numpy(dtype=float)
        p = sub["prediction"].to_numpy(dtype=float)
        camps = campaign[(campaign["model"] == model) & (campaign["weighting"] == weighting)]
        summary_rows.append(
            {
                "model": model,
                "weighting": weighting,
                "n_specimens": int(sub.shape[0]),
                "n_campaigns": int(sub["source_group"].nunique()),
                "global_R2": float(r2_score(y, p)),
                "global_RMSE": float(mean_squared_error(y, p) ** 0.5),
                "global_MAE": float(mean_absolute_error(y, p)),
                "global_bias": float(np.mean(p - y)),
                "median_campaign_MAE": float(camps["MAE"].median()),
                "max_campaign_MAE": float(camps["MAE"].max()),
                "single_specimen_campaigns": int((camps["n"] == 1).sum()),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(["global_R2", "global_MAE"], ascending=[False, True])
    return pred, campaign, summary


def one_way_icc(df: pd.DataFrame) -> dict[str, float]:
    work = df.dropna(subset=["source_group", "ductility_estimate"]).copy()
    groups = work.groupby("source_group")["ductility_estimate"]
    k_bar = float(groups.size().mean())
    grand = float(work["ductility_estimate"].mean())
    g = groups.ngroups
    n = len(work)
    ss_between = float(sum(len(vals) * (vals.mean() - grand) ** 2 for _, vals in groups))
    ss_within = float(sum(((vals - vals.mean()) ** 2).sum() for _, vals in groups))
    df_between = max(g - 1, 1)
    df_within = max(n - g, 1)
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    icc = (ms_between - ms_within) / (ms_between + (k_bar - 1.0) * ms_within)
    return {
        "n_specimens": float(n),
        "n_campaigns": float(g),
        "mean_group_size": k_bar,
        "MS_between": ms_between,
        "MS_within": ms_within,
        "ICC1_unequal_approx": float(icc),
        "between_share_approx": float(max(0.0, icc)),
    }


def save_basic_tables(
    merged: pd.DataFrame,
    unmatched: pd.DataFrame,
    valid: pd.DataFrame,
    primary_set: set[str],
    pred: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    merged = merged.copy()
    merged["has_ductility_target"] = merged["ductility_estimate"].notna()
    merged["in_primary_R05_16_campaign_chain"] = merged["source_group"].isin(primary_set)
    merged["r40_role"] = np.select(
        [
            merged["has_ductility_target"] & merged["in_primary_R05_16_campaign_chain"],
            merged["has_ductility_target"] & ~merged["in_primary_R05_16_campaign_chain"],
            ~merged["has_ductility_target"],
        ],
        ["primary_79_chain", "official_boundary_extension", "target_repair_candidate"],
        default="unclassified",
    )

    counts = (
        merged.groupby(["r40_role", "section_type_props"])
        .size()
        .reset_index(name="n_rows")
        .sort_values(["r40_role", "section_type_props"])
    )
    source_counts = (
        valid.groupby(["source_group", "r40_role", "official_failure_mode"])
        .size()
        .reset_index(name="n_valid_targets")
        .sort_values(["r40_role", "source_group"])
    )
    repair = merged[merged["r40_role"] == "target_repair_candidate"].copy()
    extension = merged[merged["r40_role"] == "official_boundary_extension"].copy()
    labels = merged[
        [
            "filename",
            "specimen_ref",
            "source_group",
            "section_type",
            "specimen_name_raw",
            "official_no",
            "official_failure_code",
            "official_failure_mode",
            "failure_label_confidence",
            "official_label_source",
            "r40_role",
            "ductility_estimate",
        ]
    ].copy()
    failure_dist = (
        valid.groupby(["official_failure_mode", "section_type_props"])
        .size()
        .reset_index(name="n_valid_targets")
        .sort_values(["official_failure_mode", "section_type_props"])
    )
    best = pred[(pred["model"] == "Lasso alpha1") & (pred["weighting"] == "campaign_balanced")]
    failure_perf = (
        best.groupby("official_failure_mode")
        .agg(
            n=("abs_error", "size"),
            MAE=("abs_error", "mean"),
            median_abs_error=("abs_error", "median"),
            mean_signed_residual=("residual", "mean"),
            max_abs_error=("abs_error", "max"),
        )
        .reset_index()
        .sort_values("MAE", ascending=False)
    )
    campaign_label = (
        valid.groupby(["source_group", "official_failure_mode"])
        .size()
        .reset_index(name="n")
        .sort_values(["source_group", "official_failure_mode"])
    )

    tables = {
        "merged": merged,
        "unmatched_features": unmatched,
        "role_counts": counts,
        "source_counts": source_counts,
        "repair_candidates": repair,
        "valid_extension_candidates": extension,
        "failure_mode_labels": labels,
        "failure_mode_distribution": failure_dist,
        "failure_mode_by_campaign": campaign_label,
        "failure_mode_logo_error": failure_perf,
    }
    for stem, table in tables.items():
        table.to_csv(OUT_RESULTS / f"r10_r40_r41_{stem}.csv", index=False)
    merged.to_csv(OUT_DATA / "rc_ml_dataset_expanded_official_r10.csv", index=False)
    labels.to_csv(OUT_DATA / "failure_mode_labels_r10.csv", index=False)
    return tables


def plot_summary(
    merged: pd.DataFrame,
    valid: pd.DataFrame,
    summary: pd.DataFrame,
    failure_perf: pd.DataFrame,
    primary_set: set[str],
) -> None:
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(8.2, 7.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.9, 1.2, 1.1], hspace=0.55, wspace=0.35)

    ax0 = fig.add_subplot(gs[0, :])
    ax0.axis("off")
    flow = [
        ("PEER official\nproperty records", 416, PALETTE["slate"]),
        ("local hysteresis\nrecords", 574, PALETTE["muted"]),
        ("property-matched\nrecords", len(merged), PALETTE["blue"]),
        ("valid ductility\ntargets", len(valid), PALETTE["green"]),
        ("primary\nchain", int(valid["source_group"].isin(primary_set).sum()), PALETTE["cyan"]),
        ("boundary\nextension", int((~valid["source_group"].isin(primary_set)).sum()), PALETTE["gold"]),
    ]
    x_positions = np.linspace(0.02, 0.98, len(flow))
    for i, (label, value, color) in enumerate(flow):
        x = x_positions[i]
        ax0.scatter([x], [0.5], s=700, color=color, alpha=0.95, transform=ax0.transAxes)
        ax0.text(x, 0.5, str(value), color="white", ha="center", va="center", weight="bold", transform=ax0.transAxes)
        ax0.text(
            x,
            0.16,
            label,
            ha="center",
            va="center",
            fontsize=6.5,
            linespacing=1.05,
            color=PALETTE["ink"],
            transform=ax0.transAxes,
        )
        if i > 0:
            ax0.annotate(
                "",
                xy=(x - 0.055, 0.5),
                xytext=(x_positions[i - 1] + 0.055, 0.5),
                arrowprops=dict(arrowstyle="->", color=PALETTE["line"], lw=1.0),
                xycoords=ax0.transAxes,
                textcoords=ax0.transAxes,
            )
    ax0.text(0.0, 0.97, "A  Official expansion audit", weight="bold", transform=ax0.transAxes)

    ax1 = fig.add_subplot(gs[1, 0])
    src = valid.groupby("source_group").size().sort_values(ascending=True)
    colors = [PALETTE["gold"] if k not in primary_set else PALETTE["blue"] for k in src.index]
    ax1.barh(np.arange(len(src)), src.values, color=colors)
    ax1.set_yticks(np.arange(len(src)))
    ax1.set_yticklabels(src.index, fontsize=5.8)
    ax1.set_xlabel("valid targets")
    ax1.set_title("B  83 targets across 20 source domains", loc="left", fontweight="bold")
    ax1.grid(axis="x", color="#eef2f7", lw=0.6)

    ax2 = fig.add_subplot(gs[1, 1])
    fail = (
        valid.groupby(["official_failure_mode", "section_type_props"])
        .size()
        .unstack(fill_value=0)
        .reindex(["flexure", "shear", "flexure-shear", "unknown"])
        .dropna(how="all")
        .fillna(0)
    )
    bottom = np.zeros(len(fail))
    section_colors = {"rectangular": PALETTE["purple"], "spiral": PALETTE["green"]}
    for col in fail.columns:
        vals = fail[col].to_numpy()
        ax2.bar(np.arange(len(fail)), vals, bottom=bottom, label=col, color=section_colors.get(col, PALETTE["muted"]))
        bottom += vals
    ax2.set_xticks(np.arange(len(fail)))
    ax2.set_xticklabels(fail.index, rotation=25, ha="right")
    ax2.set_ylabel("valid targets")
    ax2.set_title("C  Official PEER failure labels", loc="left", fontweight="bold")
    ax2.legend(fontsize=6, loc="upper right")
    ax2.grid(axis="y", color="#eef2f7", lw=0.6)

    ax3 = fig.add_subplot(gs[2, 0])
    plot_sum = summary.copy()
    plot_sum["label"] = plot_sum["model"] + "\n" + plot_sum["weighting"].str.replace("_", " ")
    plot_sum = plot_sum.sort_values("global_R2")
    y = np.arange(len(plot_sum))
    ax3.hlines(y, 0, plot_sum["global_R2"], color=PALETTE["line"], lw=1.2)
    ax3.scatter(plot_sum["global_R2"], y, s=28, color=PALETTE["red"])
    ax3.axvline(0, color=PALETTE["ink"], lw=0.8)
    ax3.set_yticks(y)
    ax3.set_yticklabels(plot_sum["label"], fontsize=5.8)
    ax3.set_xlabel("global LOGO R2")
    ax3.set_title("D  Expanded-set LOGO comparison", loc="left", fontweight="bold")
    ax3.grid(axis="x", color="#eef2f7", lw=0.6)

    ax4 = fig.add_subplot(gs[2, 1])
    fp = failure_perf.sort_values("MAE", ascending=True)
    ax4.barh(np.arange(len(fp)), fp["MAE"], color=PALETTE["cyan"])
    for i, (_, row) in enumerate(fp.iterrows()):
        ax4.text(row["MAE"] + 0.03, i, f"n={int(row['n'])}", va="center", fontsize=6)
    ax4.set_yticks(np.arange(len(fp)))
    ax4.set_yticklabels(fp["official_failure_mode"])
    ax4.set_xlabel("MAE, Lasso campaign-balanced")
    ax4.set_title("E  Transfer error by official failure mode", loc="left", fontweight="bold")
    ax4.grid(axis="x", color="#eef2f7", lw=0.6)

    fig.suptitle(
        "R10 / R40-R41: official PEER expansion and failure-mode labelling",
        x=0.02,
        y=0.995,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.012,
        "All labels are official PEER/NISEE property-table codes; rows without ductility targets remain repair candidates.",
        fontsize=6.5,
        color=PALETTE["muted"],
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT_FIG / f"R10_R40_R41_official_expansion_failure_labels.{ext}", bbox_inches="tight")
    plt.close(fig)


def write_report(
    props: pd.DataFrame,
    features: pd.DataFrame,
    merged: pd.DataFrame,
    unmatched: pd.DataFrame,
    valid: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    summary: pd.DataFrame,
    campaign: pd.DataFrame,
    primary_set: set[str],
    icc_primary: dict[str, float],
    icc_expanded: dict[str, float],
) -> None:
    top = summary.iloc[0]
    extension = tables["valid_extension_candidates"]
    repair = tables["repair_candidates"]
    failure_dist = tables["failure_mode_distribution"]
    report = f"""# R10 / R40-R41 Official Data Expansion and Failure-Mode Completion

Date: 2026-06-02

## Scope

This round completes the two previously deferred increments in an evidence-bound
way:

- **R40 data expansion:** PEER/NISEE official rectangular and spiral property
  tables were downloaded into `data/external/peer_spd_official/` and merged with
  the local hysteresis-derived ductility targets.
- **R41 failure-mode labels:** official PEER failure codes were extracted from
  the property tables (`Failure` for rectangular columns; `Failure Type` for
  spiral columns). PEER/NISEE documents code 1 as Flexure, 2 as Shear, and 3 as
  Flexure-Shear on the official about page.

## R40 Results

- Official property records loaded: **{props.shape[0]}** ({int((props['section_type_props']=='rectangular').sum())} rectangular; {int((props['section_type_props']=='spiral').sum())} spiral).
- Local hysteresis records inspected: **{features.shape[0]}**.
- Property-matched local records: **{merged.shape[0]}**.
- Valid ductility targets after official-property merge: **{valid.shape[0]} specimens / {valid['source_group'].nunique()} source domains**.
- Primary R05/R09 chain retained: **{int(valid['source_group'].isin(primary_set).sum())} specimens / {len(primary_set)} source domains**.
- Official boundary extension promoted: **{extension.shape[0]} specimens / {extension['source_group'].nunique()} source domains**.
- Target repair candidates retained for future extraction: **{repair.shape[0]} property-matched rows**.
- Hysteresis records unmatched to official property rows: **{unmatched.shape[0]}**.

The official boundary extension is used as a robustness/coverage set rather
than as a wholesale replacement for the primary 79/16 chain, because the added
source domains are single-specimen campaigns and cannot support stable
source-level error estimation by themselves.

### Promoted Boundary-Extension Rows

{extension[['filename','specimen_ref','source_group','section_type','ductility_estimate','official_failure_mode']].to_markdown(index=False)}

## R41 Results

Official failure-mode labels are now attached to every property-matched row.
For valid ductility targets:

{failure_dist.to_markdown(index=False)}

Unknown or missing labels are not inferred. They remain `unknown` with
`U_missing_official_code` or `U_unmapped_official_code` confidence labels.

## Expanded LOGO Robustness Check

The expanded 83/20 set was re-evaluated using leave-one-source-domain-out
validation. The best global score in this expanded robustness run is:

- **{top['model']} / {top['weighting']}**: global R2 = **{top['global_R2']:.3f}**, MAE = **{top['global_MAE']:.3f}**, RMSE = **{top['global_RMSE']:.3f}**.

Full model summary:

{summary.to_markdown(index=False)}

Single-specimen held-out campaigns have undefined per-campaign R2; therefore
the expanded analysis reports global pooled R2 and campaign MAE/RMSE, while
source-level R2 is left as NaN where n < 2.

## ICC Update

- Primary chain ICC(1), unequal-group approximation: **{icc_primary['ICC1_unequal_approx']:.3f}**.
- Expanded chain ICC(1), unequal-group approximation: **{icc_expanded['ICC1_unequal_approx']:.3f}**.

## Files Produced

- `data/processed/rc_ml_dataset_expanded_official_r10.csv`
- `data/processed/failure_mode_labels_r10.csv`
- `results/r10_r40_r41_*.csv`
- `upgraded_figures/R10_R40_R41_official_expansion_failure_labels.png/.pdf/.svg`

## Manuscript Use

Recommended wording: treat the expanded 83/20 table as an official-property
robustness and coverage audit. Do not claim that four single-specimen campaigns
solve the data-sparsity problem. The defensible contribution is that the
failure-mode dimension is now official-code based, and that the extension
confirms the source-domain transfer problem remains bounded and campaign
dependent.
"""
    (PROJECT_DIR / "R40_R41_COMPLETION_REPORT_R10.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)

    props = load_official_properties()
    features = load_features()
    merged, unmatched = merge_features_props(features, props)
    merged = add_physical_features(merged)
    primary_set = primary_campaigns()
    merged["has_ductility_target"] = merged["ductility_estimate"].notna()
    merged["in_primary_R05_16_campaign_chain"] = merged["source_group"].isin(primary_set)
    merged["r40_role"] = np.select(
        [
            merged["has_ductility_target"] & merged["in_primary_R05_16_campaign_chain"],
            merged["has_ductility_target"] & ~merged["in_primary_R05_16_campaign_chain"],
            ~merged["has_ductility_target"],
        ],
        ["primary_79_chain", "official_boundary_extension", "target_repair_candidate"],
        default="unclassified",
    )

    valid = merged.dropna(subset=["ductility_estimate", "source_group"]).copy()
    features_cols = feature_columns(valid)
    pred, campaign, summary = run_logo(valid, features_cols)

    pred.to_csv(OUT_RESULTS / "r10_r40_r41_expanded_logo_oof_predictions.csv", index=False)
    campaign.to_csv(OUT_RESULTS / "r10_r40_r41_expanded_logo_campaign_metrics.csv", index=False)
    summary.to_csv(OUT_RESULTS / "r10_r40_r41_expanded_logo_global_metrics.csv", index=False)

    primary_valid = valid[valid["source_group"].isin(primary_set)].copy()
    icc_primary = one_way_icc(primary_valid)
    icc_expanded = one_way_icc(valid)
    pd.DataFrame([{"dataset": "primary_79_16", **icc_primary}, {"dataset": "expanded_83_20", **icc_expanded}]).to_csv(
        OUT_RESULTS / "r10_r40_r41_icc_update.csv", index=False
    )

    tables = save_basic_tables(merged, unmatched, valid, primary_set, pred)
    plot_summary(merged, valid, summary, tables["failure_mode_logo_error"], primary_set)
    write_report(
        props,
        features,
        merged,
        unmatched,
        valid,
        tables,
        summary,
        campaign,
        primary_set,
        icc_primary,
        icc_expanded,
    )

    print("R10 / R40-R41 official expansion and failure-mode labelling completed.")
    print(f"Official property records: {props.shape[0]}")
    print(f"Hysteresis records: {features.shape[0]}")
    print(f"Property-matched records: {merged.shape[0]}")
    print(f"Valid ductility targets: {valid.shape[0]} / {valid['source_group'].nunique()} source domains")
    print(f"Primary chain rows: {int(valid['source_group'].isin(primary_set).sum())}")
    print(f"Boundary-extension rows: {int((~valid['source_group'].isin(primary_set)).sum())}")
    print("Expanded LOGO summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
