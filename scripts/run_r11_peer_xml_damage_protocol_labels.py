"""R11 PEER XML damage/protocol/degradation metadata extraction.

R10 completed coarse official PEER failure-code labels. R11 goes one level
deeper by reading PEER/NISEE XML detail records for each property-matched
specimen and extracting:

- damage observation fields: crushing, spalling, buckling, long-bar fracture,
  spiral fracture and loss of axial load capacity;
- available loading/test-context fields: test configuration, P-D code, axial
  load, top/bottom/measurement geometry fields and force-displacement links;
- source-report reference strings and comments that document special cases.

The script does not infer missing cyclic protocol text or degradation criteria.
If PEER XML only gives damage-event fields and a force-displacement data link,
that is recorded as the available evidence boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from sklearn.metrics import mean_absolute_error


PROJECT_DIR = Path(__file__).resolve().parents[1]
OFFICIAL_XML_DIR = PROJECT_DIR / "data" / "external" / "peer_spd_official" / "detail_xml"
EXPANDED_DATA = PROJECT_DIR / "data" / "processed" / "rc_ml_dataset_expanded_official_r10.csv"
R10_OOF = PROJECT_DIR / "results" / "r10_r40_r41_expanded_logo_oof_predictions.csv"
OUT_DATA = PROJECT_DIR / "data" / "processed"
OUT_RESULTS = PROJECT_DIR / "results"
OUT_FIG = PROJECT_DIR / "upgraded_figures"

BASE_XML_URL = "https://nisee.berkeley.edu/spd/servlet/display?format=xml&id={id}"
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


DAMAGE_FIELDS = {
    "crushing": "Concrete crushing",
    "spalling": "Significant spalling",
    "buckling": "Long-bar buckling",
    "longBarFracture": "Long-bar fracture",
    "spiralFracture": "Spiral fracture",
    "lossAxial": "Loss of axial load capacity",
}


COMMENT_TAGS = {
    "flexible_support_or_base": [r"flexible support", r"flexible base"],
    "axial_load_modified": [r"axial load lowered", r"axial load reduced"],
    "not_tested_to_failure": [r"not tested to failure"],
    "eccentric_vertical_load_or_pier_cap": [r"eccentric vertical load", r"pier cap"],
    "possible_joint_rotation": [r"joint rotation"],
    "no_spiral_reinforcement": [r"no spiral reinf", r"no spiral reinforcement"],
    "square_section_note": [r"square cross-section", r"\bsquare\b"],
    "psc_pile_wharf_connection": [r"psc pile-wharf"],
    "curvature_instrumentation_note": [r"curvature instrumentation"],
    "cover_scaled_or_unknown": [r"cover scaled", r"unknown concrete cover"],
    "verify_geometry_or_pd": [r"verify p-d", r"verify .*lmeas", r"verify .*ltop"],
    "splitting_bond_failure_comment": [r"splitting-bond failure"],
    "fy_assumed_or_unmeasured": [r"fy not measured", r"assumed to be"],
}


def text_of(parent: ET.Element | None, path: str) -> str:
    if parent is None:
        return ""
    node = parent.find(path)
    if node is None or node.text is None:
        return ""
    return node.text.strip()


def number(text: str) -> float:
    if text is None:
        return np.nan
    s = str(text).strip().replace(",", "")
    if not s:
        return np.nan
    return pd.to_numeric(pd.Series([s]), errors="coerce").iloc[0]


def fetch_xml(official_no: int, retries: int = 3) -> Path:
    OFFICIAL_XML_DIR.mkdir(parents=True, exist_ok=True)
    out = OFFICIAL_XML_DIR / f"id_{official_no}.xml"
    if out.exists() and out.stat().st_size > 100:
        return out
    url = BASE_XML_URL.format(id=official_no)
    last_error = None
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            out.write_text(response.text, encoding="utf-8")
            return out
        except Exception as exc:  # pragma: no cover - network variability
            last_error = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Could not fetch PEER XML id={official_no}: {last_error}")


def link_by_type(root: ET.Element, link_type: str) -> str:
    for link in root.findall(".//links/link"):
        if link.attrib.get("type", "").strip().lower() == link_type.lower():
            return (link.text or "").strip()
    return ""


def all_links(root: ET.Element) -> str:
    vals = []
    for link in root.findall(".//links/link"):
        text = (link.text or "").strip()
        if text:
            vals.append(text)
    return "; ".join(vals)


def comment_tags(comment: str) -> dict[str, bool]:
    txt = str(comment or "").lower()
    out = {}
    for tag, patterns in COMMENT_TAGS.items():
        out[f"comment_{tag}"] = any(re.search(pat, txt) for pat in patterns)
    return out


def parse_detail_xml(path: Path) -> dict[str, object]:
    root = ET.parse(path).getroot()
    test = root.find(".//columnTest")
    specimen = root.find(".//specimen")
    geometry = root.find(".//geometry")
    loading = root.find(".//loading")
    damage = root.find(".//damage")
    if test is None:
        raise ValueError(f"No columnTest in {path}")

    rec: dict[str, object] = {
        "peer_xml_id": test.attrib.get("id", ""),
        "peer_xml_version": test.attrib.get("version", ""),
        "xml_specimen_name": text_of(specimen, "name"),
        "xml_specimen_type": text_of(specimen, "type"),
        "xml_comments": text_of(specimen, "comments"),
        "xml_reference": text_of(specimen, "reference"),
        "xml_configuration": text_of(geometry, "configuration"),
        "xml_cross_section": text_of(geometry, "crossSection"),
        "xml_pd_code": text_of(loading, "PDCode"),
        "xml_axial_load_kN": number(text_of(loading, "axialLoad")),
        "xml_l_top": number(text_of(loading, "lTop")),
        "xml_l_bottom": number(text_of(loading, "lBottom")),
        "xml_l_inflection_mm": number(text_of(geometry, "lInflection")),
        "xml_l_measured_mm": number(text_of(geometry, "lMeasured")),
        "xml_data_link": link_by_type(root, "data"),
        "xml_graph_link": link_by_type(root, "graph"),
        "xml_all_links": all_links(root),
    }

    damage_count = 0
    for field in DAMAGE_FIELDS:
        val = number(text_of(damage, field))
        rec[f"damage_{field}_mm"] = val
        flag = bool(pd.notna(val) and float(val) > 0)
        rec[f"damage_{field}_flag"] = flag
        damage_count += int(flag)

    rec["damage_observation_count"] = damage_count
    rec["any_damage_observation"] = damage_count > 0
    rec["concrete_damage_flag"] = bool(
        rec["damage_crushing_flag"] or rec["damage_spalling_flag"]
    )
    rec["longitudinal_bar_instability_flag"] = bool(
        rec["damage_buckling_flag"] or rec["damage_longBarFracture_flag"]
    )
    rec["transverse_reinforcement_fracture_flag"] = bool(rec["damage_spiralFracture_flag"])
    rec["axial_capacity_loss_flag"] = bool(rec["damage_lossAxial_flag"])
    rec["xml_damage_source_confidence"] = (
        "A_PEER_XML_damage_values" if damage is not None else "U_no_PEER_XML_damage_block"
    )
    rec["loading_context_confidence"] = (
        "B_PEER_XML_configuration_PD_and_force_history_link"
        if rec["xml_configuration"] or rec["xml_pd_code"] or rec["xml_data_link"]
        else "U_no_loading_context_in_XML"
    )
    rec["cyclic_protocol_detail_status"] = (
        "force_displacement_history_available_no_text_protocol"
        if rec["xml_data_link"]
        else "no_force_displacement_link_in_XML"
    )
    rec["degradation_criterion_status"] = (
        "damage_event_displacements_available_no_explicit_failure_criterion"
        if damage is not None
        else "no_damage_event_block_in_XML"
    )
    rec.update(comment_tags(rec["xml_comments"]))
    return rec


def load_and_parse() -> pd.DataFrame:
    df = pd.read_csv(EXPANDED_DATA)
    df["official_no"] = pd.to_numeric(df["official_no"], errors="coerce").astype("Int64")
    rows = []
    for _, row in df.dropna(subset=["official_no"]).iterrows():
        official_no = int(row["official_no"])
        xml_path = fetch_xml(official_no)
        detail = parse_detail_xml(xml_path)
        base = row.to_dict()
        base["peer_xml_url"] = BASE_XML_URL.format(id=official_no)
        base["peer_xml_local_path"] = str(xml_path.relative_to(PROJECT_DIR))
        base.update(detail)
        rows.append(base)
    return pd.DataFrame(rows)


def summarize(labels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    valid = labels[labels["ductility_estimate"].notna()].copy()
    damage_flag_cols = [f"damage_{f}_flag" for f in DAMAGE_FIELDS]

    coverage = pd.DataFrame(
        [
            {"field": "PEER XML detail record", "n_valid": int(valid["peer_xml_id"].notna().sum()), "coverage": float(valid["peer_xml_id"].notna().mean())},
            {"field": "damage block", "n_valid": int(valid["xml_damage_source_confidence"].eq("A_PEER_XML_damage_values").sum()), "coverage": float(valid["xml_damage_source_confidence"].eq("A_PEER_XML_damage_values").mean())},
            {"field": "force-displacement link", "n_valid": int(valid["xml_data_link"].fillna("").ne("").sum()), "coverage": float(valid["xml_data_link"].fillna("").ne("").mean())},
            {"field": "non-empty XML comments", "n_valid": int(valid["xml_comments"].fillna("").str.strip().ne("").sum()), "coverage": float(valid["xml_comments"].fillna("").str.strip().ne("").mean())},
            {"field": "any positive damage observation", "n_valid": int(valid["any_damage_observation"].sum()), "coverage": float(valid["any_damage_observation"].mean())},
        ]
    )

    damage_dist = pd.DataFrame(
        [
            {
                "damage_field": field,
                "label": label,
                "n_valid_flagged": int(valid[f"damage_{field}_flag"].sum()),
                "coverage_flagged": float(valid[f"damage_{field}_flag"].mean()),
                "median_event_displacement_mm": float(
                    valid.loc[valid[f"damage_{field}_flag"], f"damage_{field}_mm"].median()
                )
                if valid[f"damage_{field}_flag"].any()
                else np.nan,
            }
            for field, label in DAMAGE_FIELDS.items()
        ]
    )

    by_failure = (
        valid.groupby("official_failure_mode")
        .agg(
            n=("filename", "size"),
            any_damage=("any_damage_observation", "sum"),
            concrete_damage=("concrete_damage_flag", "sum"),
            long_bar_instability=("longitudinal_bar_instability_flag", "sum"),
            transverse_fracture=("transverse_reinforcement_fracture_flag", "sum"),
            axial_capacity_loss=("axial_capacity_loss_flag", "sum"),
        )
        .reset_index()
    )

    config = (
        valid.groupby(["source_group", "xml_configuration", "xml_pd_code"])
        .size()
        .reset_index(name="n_valid")
        .sort_values(["source_group", "xml_configuration", "xml_pd_code"])
    )

    comment_cols = [c for c in valid.columns if c.startswith("comment_")]
    comment_summary = pd.DataFrame(
        [
            {
                "comment_tag": c.replace("comment_", ""),
                "n_valid": int(valid[c].sum()),
                "examples": "; ".join(
                    valid.loc[valid[c], "xml_comments"].dropna().astype(str).drop_duplicates().head(5)
                ),
            }
            for c in comment_cols
        ]
    ).sort_values("n_valid", ascending=False)

    tables = {
        "coverage": coverage,
        "damage_distribution": damage_dist,
        "damage_by_failure_mode": by_failure,
        "loading_context_by_campaign": config,
        "comment_tag_summary": comment_summary,
    }
    return tables


def damage_error_summary(labels: pd.DataFrame) -> pd.DataFrame:
    if not R10_OOF.exists():
        return pd.DataFrame()
    pred = pd.read_csv(R10_OOF)
    pred = pred[
        (pred["model"] == "Lasso alpha1") & (pred["weighting"] == "campaign_balanced")
    ].copy()
    if pred.empty:
        return pd.DataFrame()
    cols = [
        "filename",
        "any_damage_observation",
        "concrete_damage_flag",
        "longitudinal_bar_instability_flag",
        "transverse_reinforcement_fracture_flag",
        "axial_capacity_loss_flag",
    ]
    merged = pred.merge(labels[cols], on="filename", how="left")
    rows = []
    for col in cols[1:]:
        for flag, sub in merged.groupby(col, dropna=False):
            if sub.empty:
                continue
            rows.append(
                {
                    "damage_group": col,
                    "flag_value": bool(flag) if pd.notna(flag) else np.nan,
                    "n": int(sub.shape[0]),
                    "MAE": float(mean_absolute_error(sub["ductility_estimate"], sub["prediction"])),
                    "median_abs_error": float(sub["abs_error"].median()),
                    "mean_signed_residual": float(sub["residual"].mean()),
                }
            )
    return pd.DataFrame(rows)


def plot_summary(labels: pd.DataFrame, tables: dict[str, pd.DataFrame], err: pd.DataFrame) -> None:
    valid = labels[labels["ductility_estimate"].notna()].copy()
    OUT_FIG.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(8.2, 7.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.05, 1.1], hspace=0.55, wspace=0.36)

    ax0 = fig.add_subplot(gs[0, :])
    cov = tables["coverage"].copy()
    y = np.arange(len(cov))[::-1]
    ax0.barh(y, cov["coverage"], color=PALETTE["blue"])
    for yi, (_, row) in zip(y, cov.iterrows()):
        ax0.text(row["coverage"] + 0.015, yi, f"{int(row['n_valid'])}/83", va="center", fontsize=7)
    ax0.set_yticks(y)
    ax0.set_yticklabels(cov["field"])
    ax0.set_xlim(0, 1.08)
    ax0.set_xlabel("coverage among valid expanded targets")
    ax0.set_title("A  Metadata coverage from PEER XML detail records", loc="left", fontweight="bold")
    ax0.grid(axis="x", color="#eef2f7", lw=0.6)

    ax1 = fig.add_subplot(gs[1, 0])
    dmg = tables["damage_distribution"].copy()
    x = np.arange(len(dmg))
    ax1.bar(x, dmg["n_valid_flagged"], color=PALETTE["green"])
    short_labels = [
        "crushing",
        "spalling",
        "bar\nbuckling",
        "bar\nfracture",
        "spiral\nfracture",
        "axial\nloss",
    ]
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, rotation=0, ha="center")
    ax1.set_ylabel("flagged valid targets")
    ax1.set_title("B  Positive damage observations", loc="left", fontweight="bold")
    ax1.grid(axis="y", color="#eef2f7", lw=0.6)

    ax2 = fig.add_subplot(gs[1, 1])
    by = tables["damage_by_failure_mode"].copy().set_index("official_failure_mode")
    cols = ["concrete_damage", "long_bar_instability", "transverse_fracture", "axial_capacity_loss"]
    labels_short = ["concrete", "long-bar", "transverse", "axial loss"]
    bottom = np.zeros(len(by))
    colors = [PALETTE["cyan"], PALETTE["gold"], PALETTE["purple"], PALETTE["red"]]
    for col, label, color in zip(cols, labels_short, colors):
        vals = by[col].to_numpy()
        ax2.bar(np.arange(len(by)), vals, bottom=bottom, label=label, color=color)
        bottom += vals
    ax2.set_xticks(np.arange(len(by)))
    ax2.set_xticklabels(by.index, rotation=25, ha="right")
    ax2.set_ylabel("flag count")
    ax2.set_title("C  Damage flags by failure class", loc="left", fontweight="bold")
    ax2.legend(fontsize=6)
    ax2.grid(axis="y", color="#eef2f7", lw=0.6)

    ax3 = fig.add_subplot(gs[2, 0])
    cfg = valid["xml_configuration"].fillna("unknown").replace("", "unknown").value_counts()
    ax3.barh(np.arange(len(cfg)), cfg.values, color=PALETTE["slate"])
    ax3.set_yticks(np.arange(len(cfg)))
    ax3.set_yticklabels(cfg.index)
    ax3.set_xlabel("valid targets")
    ax3.set_title("D  Test configuration available in XML", loc="left", fontweight="bold")
    ax3.grid(axis="x", color="#eef2f7", lw=0.6)

    ax4 = fig.add_subplot(gs[2, 1])
    if err.empty:
        ax4.axis("off")
        ax4.text(0.02, 0.5, "No R10 OOF predictions available", transform=ax4.transAxes)
    else:
        plot = err[(err["damage_group"].isin(["any_damage_observation", "longitudinal_bar_instability_flag", "axial_capacity_loss_flag"])) & (err["flag_value"] == True)].copy()
        plot["label"] = plot["damage_group"].replace(
            {
                "any_damage_observation": "any damage",
                "longitudinal_bar_instability_flag": "long-bar instability",
                "axial_capacity_loss_flag": "axial loss",
            }
        )
        plot = plot.sort_values("MAE")
        ax4.barh(np.arange(len(plot)), plot["MAE"], color=PALETTE["red"])
        for i, (_, row) in enumerate(plot.iterrows()):
            ax4.text(row["MAE"] + 0.03, i, f"n={int(row['n'])}", va="center", fontsize=7)
        ax4.set_yticks(np.arange(len(plot)))
        ax4.set_yticklabels(plot["label"])
        ax4.set_xlabel("MAE, Lasso campaign-balanced")
        ax4.set_title("E  Transfer error for damage-flagged subsets", loc="left", fontweight="bold")
        ax4.grid(axis="x", color="#eef2f7", lw=0.6)

    fig.suptitle(
        "R11: PEER XML damage, loading-context and degradation-observation audit",
        x=0.02,
        y=0.995,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.012,
        "PEER XML gives damage-event fields and force-displacement links; full cyclic protocol text and degradation criteria are not inferred.",
        fontsize=6.5,
        color=PALETTE["muted"],
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT_FIG / f"R11_PEER_XML_damage_protocol_audit.{ext}", bbox_inches="tight")
    plt.close(fig)


def write_report(labels: pd.DataFrame, tables: dict[str, pd.DataFrame], err: pd.DataFrame) -> None:
    valid = labels[labels["ductility_estimate"].notna()].copy()
    damage_dist = tables["damage_distribution"]
    coverage = tables["coverage"]
    report = f"""# R11 PEER XML Damage / Protocol / Degradation Metadata Audit

Date: 2026-06-02

## Scope

R11 continues beyond R10 coarse official failure-mode labels by parsing PEER/NISEE
XML detail records for the property-matched specimens. The XML detail records
provide damage-event fields, test configuration, P-D code, force-displacement
links, comments and report references.

## Coverage

{coverage.to_markdown(index=False)}

## Damage Observation Fields

{damage_dist.to_markdown(index=False)}

For the 83 valid expanded targets:

- Any positive PEER XML damage observation: **{int(valid['any_damage_observation'].sum())}/{valid.shape[0]}**.
- Concrete crushing or spalling: **{int(valid['concrete_damage_flag'].sum())}/{valid.shape[0]}**.
- Longitudinal bar buckling or fracture: **{int(valid['longitudinal_bar_instability_flag'].sum())}/{valid.shape[0]}**.
- Spiral/transverse reinforcement fracture: **{int(valid['transverse_reinforcement_fracture_flag'].sum())}/{valid.shape[0]}**.
- Loss of axial load capacity: **{int(valid['axial_capacity_loss_flag'].sum())}/{valid.shape[0]}**.

## Boundary

The XML records do not provide a full textual cyclic loading protocol or a
formal degradation/failure criterion for every specimen. The defensible label
set is therefore:

- `A_PEER_XML_damage_values` for positive/zero damage-event values in PEER XML;
- `B_PEER_XML_configuration_PD_and_force_history_link` for test configuration,
  P-D code and force-displacement data links;
- `force_displacement_history_available_no_text_protocol` for rows with a force
  history link but no explicit text protocol in XML;
- `damage_event_displacements_available_no_explicit_failure_criterion` for
  rows where XML damage-event values exist but the criterion definition is not
  explicitly specified.

## Files Produced

- `data/processed/damage_protocol_labels_r11.csv`
- `data/processed/damage_protocol_labels_valid83_r11.csv`
- `results/r11_damage_protocol_*.csv`
- `upgraded_figures/R11_PEER_XML_damage_protocol_audit.png/.pdf/.svg`
"""
    (PROJECT_DIR / "R11_DAMAGE_PROTOCOL_COMPLETION_REPORT.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    labels = load_and_parse()
    labels.to_csv(OUT_DATA / "damage_protocol_labels_r11.csv", index=False)
    valid = labels[labels["ductility_estimate"].notna()].copy()
    valid.to_csv(OUT_DATA / "damage_protocol_labels_valid83_r11.csv", index=False)

    tables = summarize(labels)
    for name, table in tables.items():
        table.to_csv(OUT_RESULTS / f"r11_damage_protocol_{name}.csv", index=False)
    err = damage_error_summary(labels)
    err.to_csv(OUT_RESULTS / "r11_damage_protocol_transfer_error_by_flag.csv", index=False)
    plot_summary(labels, tables, err)
    write_report(labels, tables, err)

    print("R11 PEER XML damage/protocol metadata audit completed.")
    print(f"Property-matched rows parsed: {labels.shape[0]}")
    print(f"Valid targets parsed: {valid.shape[0]}")
    print(tables["coverage"].to_string(index=False))
    print(tables["damage_distribution"].to_string(index=False))


if __name__ == "__main__":
    main()
