"""R19 completion tables and figure/table audit for the RC-column manuscript.

This script only derives new displays from existing real analysis outputs. It
does not create synthetic data, admit repair candidates, or change the target
definition.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "upgraded_figures"
ROUND = ROOT / "rounds" / "R19_completion_four_model_2026-06-02"
SEED = 20260602
N_BOOT = 5000


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    return {
        "R2": r2_score_np(y_true, y_pred),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAE": float(np.mean(np.abs(err))),
        "Bias": float(np.mean(err)),
    }


def source_bootstrap(df: pd.DataFrame, n_boot: int = N_BOOT) -> dict[str, float]:
    rng = np.random.default_rng(SEED)
    y = df["ductility_estimate"].to_numpy(float)
    p = df["prediction"].to_numpy(float)
    groups = df["source_group"].astype(str).to_numpy()
    unique_groups = np.array(sorted(pd.unique(groups)))
    group_indices = {g: np.where(groups == g)[0] for g in unique_groups}

    boot = {"R2": [], "RMSE": [], "MAE": [], "Bias": []}
    for _ in range(n_boot):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([group_indices[g] for g in sampled_groups])
        metrics = metric_dict(y[idx], p[idx])
        for key, value in metrics.items():
            if math.isfinite(value):
                boot[key].append(value)

    out: dict[str, float] = {}
    for key, values in boot.items():
        arr = np.asarray(values, dtype=float)
        out[f"{key}_boot_mean"] = float(np.mean(arr))
        out[f"{key}_ci_low"] = float(np.quantile(arr, 0.025))
        out[f"{key}_ci_high"] = float(np.quantile(arr, 0.975))
    return out


def fmt_signed(x: float, digits: int = 3) -> str:
    if pd.isna(x):
        return "NA"
    return f"{x:+.{digits}f}"


def fmt_plain(x: float, digits: int = 3) -> str:
    if pd.isna(x):
        return "NA"
    return f"{x:.{digits}f}"


def fmt_interval(row: pd.Series, metric: str, signed: bool = False) -> str:
    lo = row[f"{metric}_ci_low"]
    hi = row[f"{metric}_ci_high"]
    formatter = fmt_signed if signed else fmt_plain
    return f"[{formatter(lo)}, {formatter(hi)}]"


def build_logo_bootstrap_tables() -> pd.DataFrame:
    logo = pd.read_csv(RESULTS / "r05_logo_oof_predictions.csv")
    balanced = pd.read_csv(RESULTS / "r09_domain_balanced_oof_predictions.csv")

    table_rows = []
    source_frames: list[tuple[str, pd.DataFrame, str]] = []
    r05_models = [
        "Dummy mean",
        "Ridge alpha10 + all",
        "Lasso alpha1 + all",
        "ElasticNet alpha1 + physics",
        "DecisionTree-3 + all",
        "HistGBDT base",
        "HistGBDT +physics L2=10",
    ]
    for model in r05_models:
        source_frames.append((model, logo.loc[logo["model"] == model].copy(), "specimen_weighted"))
    for model in ["Lasso alpha1 + all", "Ridge alpha10 + all"]:
        frame = balanced.loc[
            (balanced["model"] == model) & (balanced["weighting"] == "campaign_balanced")
        ].copy()
        source_frames.append((f"{model}, campaign-balanced", frame, "campaign_balanced"))

    for display_model, frame, weighting in source_frames:
        y = frame["ductility_estimate"].to_numpy(float)
        p = frame["prediction"].to_numpy(float)
        metrics = metric_dict(y, p)
        boot = source_bootstrap(frame)
        table_rows.append(
            {
                "model": display_model,
                "weighting": weighting,
                "n_specimens": int(len(frame)),
                "n_sources": int(frame["source_group"].nunique()),
                **metrics,
                **boot,
            }
        )

    metrics_df = pd.DataFrame(table_rows)
    metrics_df.to_csv(RESULTS / "r19_logo_model_metrics_with_source_bootstrap_ci.csv", index=False)

    order = [
        "Lasso alpha1 + all, campaign-balanced",
        "Lasso alpha1 + all",
        "HistGBDT +physics L2=10",
        "ElasticNet alpha1 + physics",
        "Dummy mean",
        "HistGBDT base",
        "Ridge alpha10 + all",
        "Ridge alpha10 + all, campaign-balanced",
        "DecisionTree-3 + all",
    ]
    display = metrics_df.set_index("model").loc[order].reset_index()
    display["R2_display"] = display["R2"].map(fmt_signed)
    display["R2_95pct_source_interval"] = display.apply(lambda r: fmt_interval(r, "R2", True), axis=1)
    display["RMSE_display"] = display["RMSE"].map(fmt_plain)
    display["MAE_display"] = display["MAE"].map(fmt_plain)
    display["MAE_95pct_source_interval"] = display.apply(lambda r: fmt_interval(r, "MAE", False), axis=1)
    display["Bias_display"] = display["Bias"].map(fmt_signed)
    table3 = display[
        [
            "model",
            "R2_display",
            "R2_95pct_source_interval",
            "RMSE_display",
            "MAE_display",
            "MAE_95pct_source_interval",
            "Bias_display",
        ]
    ].rename(
        columns={
            "model": "Model",
            "R2_display": "R2",
            "R2_95pct_source_interval": "R2 95% source interval",
            "RMSE_display": "RMSE",
            "MAE_display": "MAE",
            "MAE_95pct_source_interval": "MAE 95% source interval",
            "Bias_display": "Bias",
        }
    )
    table3.to_csv(RESULTS / "r19_table3_logo_display_with_ci.csv", index=False)
    return table3


def build_mechanism_table() -> pd.DataFrame:
    table = pd.read_csv(RESULTS / "r18_mechanism_observability_maintext.csv")
    temporal = {
        "Official PEER failure code": "Post-test outcome class; diagnostic only",
        "PEER XML damage block": "Post-test damage-event metadata; diagnostic only",
        "Positive XML damage-event values": "Post-test event observations; diagnostic only",
        "Force-displacement link": "Traceability record; not a predictor",
        "XML comments": "Provenance/context metadata; uneven availability",
        "Explicit cyclic protocol / degradation criterion": "Pre-test protocol plus outcome criterion needed; partial/not uniform",
    }
    table.insert(2, "temporal_availability", table["observable_layer"].map(temporal))
    table = table.rename(
        columns={
            "observable_layer": "Metadata layer",
            "coverage": "Coverage",
            "temporal_availability": "Temporal availability",
            "permitted_interpretation": "What it supports",
            "claim_boundary": "Boundary",
        }
    )
    table.to_csv(RESULTS / "r19_table5_mechanism_temporal_availability.csv", index=False)
    return table


def build_source_design_table() -> pd.DataFrame:
    src = pd.read_csv(RESULTS / "r26_joint_coverage_observability_source_selection_summary.csv")
    keep = [
        (6, "maxmin_mechanical_coverage", "campaign_balanced"),
        (6, "random", "campaign_balanced"),
        (14, "maxmin_mechanical_coverage", "campaign_balanced"),
        (14, "random", "campaign_balanced"),
        (14, "joint_coverage_observability_lambda_0.50", "campaign_balanced"),
        (16, "maxmin_mechanical_coverage", "campaign_balanced"),
        (16, "random", "campaign_balanced"),
        (16, "joint_coverage_observability_lambda_0.50", "campaign_balanced"),
    ]
    rows = []
    label = {
        "maxmin_mechanical_coverage": "Max-min mechanical coverage",
        "random": "Random sources",
        "joint_coverage_observability_lambda_0.50": "Joint coverage-observability, lambda = 0.50",
    }
    for k, strategy, weighting in keep:
        row = src.loc[(src["k"] == k) & (src["strategy"] == strategy) & (src["weighting"] == weighting)].iloc[0]
        rows.append(
            {
                "Selected source domains": int(k),
                "Selection strategy": label[strategy],
                "Draws": int(row["n_draws"]),
                "Median R2": fmt_signed(float(row["median_R2"])),
                "R2 5-95% range": f"[{fmt_signed(float(row['q05_R2']))}, {fmt_signed(float(row['q95_R2']))}]",
                "Median MAE": fmt_plain(float(row["median_MAE"])),
                "MAE 5-95% range": f"[{fmt_plain(float(row['q05_MAE']))}, {fmt_plain(float(row['q95_MAE']))}]",
                "Median coverage gap": fmt_plain(float(row["median_coverage_gap"])),
                "Median selected observability": fmt_plain(float(row["median_selected_observability"])),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "r19_table7_source_design_display_with_uncertainty.csv", index=False)
    return table


def build_source_size_distribution() -> tuple[pd.DataFrame, pd.DataFrame]:
    logo = pd.read_csv(RESULTS / "r05_logo_oof_predictions.csv")
    primary = (
        logo.loc[logo["model"] == "Dummy mean"]
        .groupby("source_group", as_index=False)
        .size()
        .rename(columns={"size": "n_valid_targets"})
    )
    primary.insert(0, "scope", "primary_79_chain")
    primary["role"] = "primary transfer source"

    expanded_raw = pd.read_csv(RESULTS / "r10_r40_r41_source_counts.csv")
    expanded = (
        expanded_raw.groupby(["source_group", "r40_role"], as_index=False)["n_valid_targets"]
        .sum()
        .rename(columns={"r40_role": "role"})
    )
    expanded.insert(0, "scope", "official_83_20_audit")

    combined = pd.concat([primary, expanded], ignore_index=True)
    combined.to_csv(RESULTS / "r19_source_domain_sample_size_distribution.csv", index=False)

    summary_rows = []
    for scope, group in combined.groupby("scope"):
        counts = group["n_valid_targets"].to_numpy(float)
        summary_rows.append(
            {
                "scope": scope,
                "n_sources": int(len(counts)),
                "n_targets": int(np.sum(counts)),
                "min_targets_per_source": int(np.min(counts)),
                "median_targets_per_source": float(np.median(counts)),
                "max_targets_per_source": int(np.max(counts)),
                "n_single_specimen_sources": int(np.sum(counts == 1)),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "r19_source_domain_sample_size_summary.csv", index=False)
    return combined, summary


def image_info(path: Path) -> tuple[str, str]:
    if not path.exists():
        return ("missing", "")
    try:
        from PIL import Image

        with Image.open(path) as im:
            return ("exists", f"{im.width}x{im.height}")
    except Exception as exc:  # pragma: no cover - optional image metadata
        return ("exists", f"dimension_unreadable: {exc}")


def build_figure_table_audit() -> pd.DataFrame:
    figure_sources = {
        "Fig. 1": "R05_campaign_domain_atlas.png",
        "Fig. 2": "R05_logo_transfer_map.png",
        "Fig. 3": "R08_mechanical_domain_distance_transfer_risk.png",
        "Fig. 4": "R08_failure_regime_proxy_transfer.png",
        "Fig. 5": "R08_coverage_aware_source_selection.png",
        "Fig. 6": "R05_feature_taxonomy.png",
        "Fig. 7": "R17_EESD_hard_increment_hierarchy_design_probe.png",
    }
    figure_jobs = {
        "Fig. 1": ("Mechanism/source-domain atlas", "Core", "Keep as opening evidence"),
        "Fig. 2": ("LOGO transfer map and campaign error structure", "Core", "Keep as main model evidence"),
        "Fig. 3": ("Mechanical distance as diagnostic transfer risk", "Diagnostic", "Caption must avoid deterministic predictor wording"),
        "Fig. 4": ("Proxy-regime error localization", "Diagnostic", "Caption must state proxy labels are not observed failure modes"),
        "Fig. 5": ("Coverage-aware source design", "Core", "Keep; include clipped-tail/source-data note"),
        "Fig. 6": ("Pre-test feature taxonomy and source-risk carriers", "Core/diagnostic", "Caption must separate pre-test descriptors from post-test metadata"),
        "Fig. 7": ("Target boundary, source hierarchy and boundary probes", "Core", "Caption must warn that boundary probes are not external validation"),
    }
    rows = []
    for item, filename in figure_sources.items():
        status, dims = image_info(FIGURES / filename)
        job, keep, fix = figure_jobs[item]
        rows.append(
            {
                "item": item,
                "type": "figure",
                "source_file": f"upgraded_figures/{filename}",
                "file_status": status,
                "pixel_dimensions": dims,
                "manuscript_job": job,
                "keep_status": keep,
                "required_fix_or_note": fix,
            }
        )

    table_jobs = {
        "Table 1": ("Evidence hierarchy and claim boundary", "Keep", "Retains claim discipline across evidence layers"),
        "Table 2": ("Random vs grouped validation contrast", "Keep", "Directly supports source-aware validation problem"),
        "Table 3": ("LOGO model metrics with source uncertainty", "Keep", "R19 adds R2 and MAE source-level intervals"),
        "Table 4": ("Source-count learning curve", "Keep", "Supports source diversity not just specimen count"),
        "Table 5": ("Mechanism metadata observability", "Keep", "R19 adds temporal availability column"),
        "Table 6": ("Mixed-effect hierarchy diagnostic", "Keep", "Supports unresolved source effects after mechanics"),
        "Table 7": ("83/20 source-design uncertainty", "Keep", "R19 adds R2/MAE 5-95% ranges"),
        "Table 8": ("Family-level validation-unit literature matrix", "Keep", "Must remain conservative until full article-level coding"),
    }
    for item, (job, keep, fix) in table_jobs.items():
        rows.append(
            {
                "item": item,
                "type": "table",
                "source_file": "UPGRADED_MANUSCRIPT_DRAFT.md",
                "file_status": "embedded",
                "pixel_dimensions": "",
                "manuscript_job": job,
                "keep_status": keep,
                "required_fix_or_note": fix,
            }
        )
    audit = pd.DataFrame(rows)
    audit.to_csv(RESULTS / "r19_figure_table_audit.csv", index=False)
    return audit


def create_contact_sheet() -> None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return

    files = [
        "R05_campaign_domain_atlas.png",
        "R05_logo_transfer_map.png",
        "R08_mechanical_domain_distance_transfer_risk.png",
        "R08_failure_regime_proxy_transfer.png",
        "R08_coverage_aware_source_selection.png",
        "R05_feature_taxonomy.png",
        "R17_EESD_hard_increment_hierarchy_design_probe.png",
    ]
    thumbs = []
    for idx, file in enumerate(files, 1):
        p = FIGURES / file
        if not p.exists():
            continue
        with Image.open(p) as im:
            im = im.convert("RGB")
            im.thumbnail((420, 280))
            tile = Image.new("RGB", (450, 330), "white")
            x = (450 - im.width) // 2
            tile.paste(im, (x, 28))
            draw = ImageDraw.Draw(tile)
            try:
                font = ImageFont.truetype("arial.ttf", 16)
            except Exception:
                font = ImageFont.load_default()
            draw.text((12, 8), f"Fig. {idx}: {file}", fill=(0, 0, 0), font=font)
            thumbs.append(tile)
    if not thumbs:
        return
    cols = 2
    rows = int(math.ceil(len(thumbs) / cols))
    sheet = Image.new("RGB", (cols * 450, rows * 330), "white")
    for i, tile in enumerate(thumbs):
        sheet.paste(tile, ((i % cols) * 450, (i // cols) * 330))
    out = FIGURES / "R19_main_figure_contact_sheet.png"
    sheet.save(out, dpi=(180, 180))


def write_report(
    table3: pd.DataFrame,
    table5: pd.DataFrame,
    table7: pd.DataFrame,
    audit: pd.DataFrame,
    source_summary: pd.DataFrame,
) -> None:
    ROUND.mkdir(parents=True, exist_ok=True)
    report = [
        "# R19 completion audit report",
        "",
        f"Date: 2026-06-02",
        "",
        "## Generated outputs",
        "",
        "- `results/r19_logo_model_metrics_with_source_bootstrap_ci.csv`",
        "- `results/r19_table3_logo_display_with_ci.csv`",
        "- `results/r19_table5_mechanism_temporal_availability.csv`",
        "- `results/r19_table7_source_design_display_with_uncertainty.csv`",
        "- `results/r19_figure_table_audit.csv`",
        "- `results/r19_source_domain_sample_size_distribution.csv`",
        "- `results/r19_source_domain_sample_size_summary.csv`",
        "- `upgraded_figures/R19_main_figure_contact_sheet.png`",
        "",
        "## Claim-level implications",
        "",
        "1. Table 3 now reports source-level uncertainty for LOGO R2 and MAE, preventing point-estimate overclaiming.",
        "2. Table 5 now separates post-test diagnostic metadata, traceability metadata and missing pre-test protocol/degradation information.",
        "3. Table 7 now exposes the unstable 5-95% ranges in source-design experiments, so coverage selection is presented as a design diagnostic rather than a solved algorithm.",
        "4. Source-domain sample-size summaries now make clear that the primary chain has uneven campaign sizes and the expanded audit includes single-specimen boundary sources.",
        "5. The figure/table audit keeps all main displays but requires conservative captions for Fig. 3, Fig. 4, Fig. 6, Fig. 7 and Table 8.",
        "",
        "## Table 3 preview",
        "",
        table3.to_markdown(index=False),
        "",
        "## Table 5 preview",
        "",
        table5.to_markdown(index=False),
        "",
        "## Table 7 preview",
        "",
        table7.to_markdown(index=False),
        "",
        "## Source-domain sample-size summary",
        "",
        source_summary.to_markdown(index=False),
        "",
        "## Figure/table audit preview",
        "",
        audit.to_markdown(index=False),
        "",
    ]
    (ROOT / "R19_COMPLETION_AUDIT_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    (ROUND / "figure_table_audit_summary.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    table3 = build_logo_bootstrap_tables()
    table5 = build_mechanism_table()
    table7 = build_source_design_table()
    _, source_summary = build_source_size_distribution()
    audit = build_figure_table_audit()
    create_contact_sheet()
    write_report(table3, table5, table7, audit, source_summary)
    print("R19 completion tables and audit files written.")


if __name__ == "__main__":
    main()
