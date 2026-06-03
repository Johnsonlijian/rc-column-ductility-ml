from __future__ import annotations

from pathlib import Path
from textwrap import dedent
import importlib.util
import sys
import time
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests


PROJECT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT / "scripts"
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"
PROCESSED = PROJECT / "data" / "processed"
OFFICIAL = PROJECT / "data" / "external" / "peer_spd_official"
XML_CACHE = OFFICIAL / "detail_xml_R30_verified"
TX_CACHE = PROJECT / "data" / "external" / "peer_spd_public_txfiles_R30"
ROUNDS = PROJECT / "rounds" / "R30_verified_public_campaign_expansion_2026-06-03"

PEER_XML_URL = "https://nisee.berkeley.edu/spd/servlet/display?format=xml&id={official_no}"
REQUEST_TIMEOUT = 30
YIELD_RATIO = 0.70
SEED = 20260603


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


r10 = load_module("r10_r30", SCRIPTS / "run_r10_r40_r41_official_expansion_failure_labels.py")
extract = load_module("extract_r30", SCRIPTS / "extract_peer_spd.py")


def ensure_dirs() -> None:
    for path in [RESULTS, FIGURES, PROCESSED, XML_CACHE, TX_CACHE, ROUNDS]:
        path.mkdir(parents=True, exist_ok=True)


def get_text(url: str) -> str:
    response = requests.get(url, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    response.encoding = response.encoding or "ISO-8859-1"
    return response.text


def xml_path_for(official_no: int) -> Path:
    return XML_CACHE / f"id_{official_no}.xml"


def source_xml_path_for(official_no: int) -> Path:
    return OFFICIAL / "detail_xml" / f"id_{official_no}.xml"


def fetch_xml(official_no: int) -> str:
    cached = xml_path_for(official_no)
    if cached.exists():
        return cached.read_text(encoding="ISO-8859-1", errors="replace")
    local = source_xml_path_for(official_no)
    if local.exists():
        text = local.read_text(encoding="ISO-8859-1", errors="replace")
        cached.write_text(text, encoding="ISO-8859-1", errors="replace")
        return text
    text = get_text(PEER_XML_URL.format(official_no=official_no))
    cached.write_text(text, encoding="ISO-8859-1", errors="replace")
    time.sleep(0.03)
    return text


def parse_xml_links(text: str) -> dict[str, str | int | float | None]:
    root = ET.fromstring(text)
    test = root.find(".//columnTest")
    if test is None:
        return {}
    official_id = test.attrib.get("id", "")
    name = (root.findtext(".//specimen/name") or "").strip()
    specimen_type = (root.findtext(".//specimen/type") or "").strip()
    reference = (root.findtext(".//specimen/reference") or "").strip()
    failure_type = (root.findtext(".//failureType") or "").strip()
    damage = {}
    for tag in ["crushing", "spalling", "buckling", "longBarFracture", "spiralFracture", "lossAxial"]:
        value = root.findtext(f".//damage/{tag}")
        damage[f"damage_{tag}_mm"] = pd.to_numeric(value, errors="coerce") if value not in [None, ""] else np.nan
    data_url = None
    graph_url = None
    for link in root.findall(".//link"):
        if link.attrib.get("type") == "data":
            data_url = (link.text or "").strip()
        elif link.attrib.get("type") == "graph":
            graph_url = (link.text or "").strip()
    out: dict[str, str | int | float | None] = {
        "official_xml_id": official_id,
        "xml_specimen_name": name,
        "xml_specimen_type": specimen_type,
        "xml_reference": reference,
        "xml_failure_type": failure_type,
        "public_data_url": data_url,
        "public_graph_url": graph_url,
        "public_data_filename": Path(data_url).name if data_url else "",
    }
    out.update(damage)
    return out


def download_txfile(url: str) -> Path | None:
    if not url:
        return None
    filename = Path(url).name
    path = TX_CACHE / filename
    if path.exists() and path.stat().st_size > 0:
        return path
    response = requests.get(url, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    path.write_bytes(response.content)
    time.sleep(0.03)
    return path


def source_group_from_public_record(name: str, reference: str, parsed_ref: str) -> str:
    text = " ".join([str(name), str(reference), str(parsed_ref)])
    if "NIST" in str(name):
        return "nist_na"
    year = None
    import re

    m = re.search(r"(19\d{2}|20\d{2})", text)
    if m:
        year = m.group(1)
    base = str(name).split(",")[0].strip()
    lead = re.sub(r"[^A-Za-z]", "", base.split()[0] if base else "unk").lower()
    if not lead:
        lead = "unk"
    return f"{lead}_{year or 'na'}"


def build_public_xml_index(props: pd.DataFrame, official_nos: list[int]) -> pd.DataFrame:
    rows = []
    for official_no in sorted(set(int(x) for x in official_nos)):
        try:
            xml_text = fetch_xml(int(official_no))
            rec = parse_xml_links(xml_text)
            rec["official_no"] = int(official_no)
            rec["xml_fetch_status"] = "ok"
        except Exception as exc:
            rec = {"official_no": int(official_no), "xml_fetch_status": f"failed: {type(exc).__name__}: {exc}"}
        rows.append(rec)
    index = pd.DataFrame(rows)
    index.to_csv(RESULTS / "r30_peer_public_xml_link_index.csv", index=False)
    return index


def build_public_features(props: pd.DataFrame, index: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    prop_cols = [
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
    ]
    merged = index.merge(props[prop_cols], on="official_no", how="left")
    rows = []
    audit_rows = []
    for row in merged.to_dict("records"):
        url = row.get("public_data_url", "")
        official_no = row.get("official_no")
        try:
            path = download_txfile(str(url)) if url else None
            if path is None:
                raise ValueError("no public data url")
            parsed = extract.parse_hysteresis_file(path, yield_ratio=YIELD_RATIO)
            if parsed is None:
                raise ValueError("parser returned no record")
            rec = dict(row)
            rec.update(parsed)
            rec["section_type"] = str(row.get("section_type_props", parsed.get("section_type", "unknown"))).lower()
            rec["source_group"] = source_group_from_public_record(
                str(row.get("xml_specimen_name", "")),
                str(row.get("xml_reference", "")),
                str(parsed.get("specimen_ref", "")),
            )
            rec["r30_public_provenance"] = "PEER_SPD_XML_data_link"
            rec["r30_target_source"] = "downloaded_public_txfile_reparsed_yield70"
            rows.append(rec)
            audit_rows.append(
                {
                    "official_no": official_no,
                    "filename": parsed.get("filename", ""),
                    "xml_name": row.get("xml_specimen_name", ""),
                    "public_data_url": url,
                    "download_status": "ok",
                    "n_data_points": parsed.get("n_data_points"),
                    "ductility_estimate": parsed.get("ductility_estimate"),
                }
            )
        except Exception as exc:
            audit_rows.append(
                {
                    "official_no": official_no,
                    "filename": row.get("public_data_filename", ""),
                    "xml_name": row.get("xml_specimen_name", ""),
                    "public_data_url": url,
                    "download_status": f"failed: {type(exc).__name__}: {exc}",
                    "n_data_points": np.nan,
                    "ductility_estimate": np.nan,
                }
            )
    features = pd.DataFrame(rows)
    audit = pd.DataFrame(audit_rows)
    if not features.empty:
        features = r10.add_physical_features(features)
    features.to_csv(RESULTS / "r30_public_txfile_reparsed_features_all.csv", index=False)
    audit.to_csv(RESULTS / "r30_public_txfile_download_parse_audit.csv", index=False)
    return features, audit


def focus_official_numbers(props: pd.DataFrame) -> tuple[list[int], pd.DataFrame]:
    repair = pd.read_csv(RESULTS / "r10_r40_r41_repair_candidates.csv")
    focus_ids: set[int] = set()

    # A1 official seeds and NIST companion records.
    for pattern in [
        "Arakawa et al. 1982",
        "Imai and Yamamoto 1986",
        "Chai, Priestley",
        "NIST",
    ]:
        matched = props[
            props["specimen_name_raw"].astype(str).str.contains(
                pattern, case=False, na=False, regex=False
            )
        ]
        focus_ids.update(matched["official_no"].dropna().astype(int).tolist())

    # A2 target-repair candidates.
    focus_ids.update(repair["official_no"].dropna().astype(int).tolist())

    # B-class requested public-data closure; Zhou is included as a verified
    # adjacent B-class source because it closes cleanly through PEER XML links.
    for pattern in [
        "Wight and Sozen 1973",
        "Mo and Wang 2000",
        "Zhou et al. 1987",
    ]:
        matched = props[
            props["specimen_name_raw"].astype(str).str.contains(
                pattern, case=False, na=False, regex=False
            )
        ]
        focus_ids.update(matched["official_no"].dropna().astype(int).tolist())

    focus_table = props[props["official_no"].astype(int).isin(focus_ids)].copy()
    focus_table.to_csv(RESULTS / "r30_focus_official_records_to_verify.csv", index=False)
    return sorted(focus_ids), focus_table


def build_verified_dataset(public_features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    current = pd.read_csv(PROCESSED / "rc_ml_dataset.csv")
    current["ductility_estimate"] = pd.to_numeric(current["ductility_estimate"], errors="coerce")
    current_valid = current[
        current["ductility_estimate"].notna() & (current["ductility_estimate"] > 0)
    ].copy()
    current_valid_counts = current_valid["source_group"].value_counts()
    current_robust = current_valid[
        current_valid["source_group"].isin(current_valid_counts[current_valid_counts >= 2].index)
    ].copy()
    current["r30_dataset_role"] = "primary_R26_79"
    current["r30_public_provenance"] = current.get("r30_public_provenance", "preexisting_primary_dataset")
    current_files = set(current["filename"].astype(str))

    valid = public_features.copy()
    valid["ductility_estimate"] = pd.to_numeric(valid["ductility_estimate"], errors="coerce")
    valid = valid[valid["ductility_estimate"].notna() & (valid["ductility_estimate"] > 0)].copy()
    valid = valid.drop_duplicates(subset=["filename"]).copy()
    new_rows = valid[~valid["filename"].astype(str).isin(current_files)].copy()
    new_rows["r30_dataset_role"] = "verified_public_expansion"

    # Harmonize to current/public union.
    all_cols = sorted(set(current.columns).union(new_rows.columns))
    dataset_all = pd.concat(
        [current.reindex(columns=all_cols), new_rows.reindex(columns=all_cols)],
        ignore_index=True,
    )
    dataset_all = dataset_all.drop_duplicates(subset=["filename"], keep="first").copy()
    dataset_all = r10.add_physical_features(dataset_all)
    dataset_all["ductility_estimate"] = pd.to_numeric(dataset_all["ductility_estimate"], errors="coerce")
    dataset_all = dataset_all[
        dataset_all["ductility_estimate"].notna() & (dataset_all["ductility_estimate"] > 0)
    ].copy()

    counts = dataset_all["source_group"].value_counts()
    robust_sources = counts[counts >= 2].index
    dataset_robust = dataset_all[dataset_all["source_group"].isin(robust_sources)].copy()

    dataset_all.to_csv(PROCESSED / "rc_ml_dataset_r30_verified_public_expansion_all.csv", index=False)
    dataset_robust.to_csv(PROCESSED / "rc_ml_dataset_r30_verified_public_expansion_robust.csv", index=False)

    row_audit = pd.DataFrame(
        [
            {
                "dataset": "R26 target-valid audit chain",
                "n_rows": int(len(current_valid)),
                "n_sources": int(current_valid["source_group"].nunique()),
                "n_single_specimen_sources": int((current_valid["source_group"].value_counts() == 1).sum()),
            },
            {
                "dataset": "R26 robust LOGO baseline",
                "n_rows": int(len(current_robust)),
                "n_sources": int(current_robust["source_group"].nunique()),
                "n_single_specimen_sources": int((current_robust["source_group"].value_counts() == 1).sum()),
            },
            {
                "dataset": "R30 target-valid verified public expansion",
                "n_rows": int(len(dataset_all)),
                "n_sources": int(dataset_all["source_group"].nunique()),
                "n_single_specimen_sources": int((dataset_all["source_group"].value_counts() == 1).sum()),
            },
            {
                "dataset": "R30 robust LOGO analysis set",
                "n_rows": int(len(dataset_robust)),
                "n_sources": int(dataset_robust["source_group"].nunique()),
                "n_single_specimen_sources": int((dataset_robust["source_group"].value_counts() == 1).sum()),
            },
            {
                "dataset": "New verified public rows added",
                "n_rows": int(len(new_rows)),
                "n_sources": int(new_rows["source_group"].nunique()),
                "n_single_specimen_sources": int((new_rows["source_group"].value_counts() == 1).sum()),
            },
        ]
    )
    row_audit.to_csv(RESULTS / "r30_verified_public_expansion_dataset_counts.csv", index=False)
    new_rows.to_csv(RESULTS / "r30_new_verified_public_rows_added.csv", index=False)
    return dataset_all, dataset_robust


def run_logo_for_r30(dataset_robust: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features = r10.feature_columns(dataset_robust)
    pred, campaign, summary = r10.run_logo(dataset_robust, features)
    pred.to_csv(RESULTS / "r30_verified_public_expansion_logo_oof_predictions.csv", index=False)
    campaign.to_csv(RESULTS / "r30_verified_public_expansion_logo_campaign_metrics.csv", index=False)
    summary.to_csv(RESULTS / "r30_verified_public_expansion_logo_global_metrics.csv", index=False)
    return pred, campaign, summary


def targeted_resolution_tables(public_features: pd.DataFrame, dataset_all: pd.DataFrame) -> pd.DataFrame:
    requested_sources = {
        "A1_imai_1986": ["imai_1986"],
        "A1_arakawa_1982": ["arakawa_1982"],
        "A1_chai_1991": ["chai_1991"],
        "A1_nist_na": ["nist_na"],
        "B_wight_sozen_1973": ["wight_1973"],
        "B_mo_wang_2000": ["mo_2000"],
        "B_thompson_wallace_1994": ["thompson_1994"],
        "B_zhou_1987_bonus": ["zhou_1987"],
    }
    rows = []
    for item, groups in requested_sources.items():
        sub = dataset_all[dataset_all["source_group"].isin(groups)].copy()
        public_sub = public_features[public_features["source_group"].isin(groups)].copy()
        if item == "B_thompson_wallace_1994":
            status = "blocked_no_PEER_official_property_or_xml_link_found"
        elif len(sub) == 0:
            status = "not_added_no_verified_target"
        elif item.startswith("A1") and sub["r30_dataset_role"].astype(str).eq("verified_public_expansion").sum() == 0:
            status = "checked_no_new_companion_with_valid_target_beyond_existing_rows"
        else:
            status = "verified_and_available"
        mode_frames = []
        if len(sub):
            mode_frames.append(sub)
        if len(public_sub):
            mode_frames.append(public_sub)
        mode_source = pd.concat(mode_frames, ignore_index=True) if mode_frames else pd.DataFrame()
        rows.append(
            {
                "requested_item": item,
                "mapped_source_groups": ";".join(groups),
                "status": status,
                "n_rows_in_R30_all": int(len(sub)),
                "n_new_rows_added": int(sub["r30_dataset_role"].astype(str).eq("verified_public_expansion").sum()) if len(sub) else 0,
                "n_public_reparsed_rows": int(len(public_sub)),
                "n_valid_public_targets": int(public_sub["ductility_estimate"].notna().sum()) if len(public_sub) else 0,
                "failure_modes": "; ".join(sorted(mode_source["official_failure_mode"].dropna().astype(str).unique())) if len(mode_source) and "official_failure_mode" in mode_source.columns else "",
                "note": "",
            }
        )
    repair = pd.read_csv(RESULTS / "r10_r40_r41_repair_candidates.csv")
    repair_files = set(repair["filename"].astype(str))
    reparsed = public_features[public_features["filename"].astype(str).isin(repair_files)].copy()
    repair_status = repair.merge(
        reparsed[["filename", "ductility_estimate", "backbone_yield_disp", "backbone_ult_disp", "public_data_url"]],
        on="filename",
        how="left",
        suffixes=("_old", "_r30_reparsed"),
    )
    repair_status["r30_repair_status"] = np.where(
        repair_status["ductility_estimate_r30_reparsed"].notna()
        & (pd.to_numeric(repair_status["ductility_estimate_r30_reparsed"], errors="coerce") > 0),
        "repair_succeeded",
        "still_unusable_reparsed_target_missing_or_nonpositive",
    )
    repair_status.to_csv(RESULTS / "r30_a2_target_repair_reparsed_status.csv", index=False)

    resolution = pd.DataFrame(rows)
    resolution.to_csv(RESULTS / "r30_requested_increment_resolution_table.csv", index=False)
    return resolution


def draw_figures(summary: pd.DataFrame, counts: pd.DataFrame, resolution: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "figure.dpi": 150,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(11.5, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax_counts = fig.add_subplot(gs[0, 0])
    ax_logo = fig.add_subplot(gs[0, 1])
    ax_res = fig.add_subplot(gs[1, :])

    labels = counts["dataset"].str.replace("R30 ", "", regex=False).str.replace(" verified public expansion", "", regex=False)
    x = np.arange(len(counts))
    ax_counts.bar(x - 0.18, counts["n_rows"], width=0.36, label="specimens", color="#2b6cb0")
    ax_counts.bar(x + 0.18, counts["n_sources"], width=0.36, label="sources", color="#dd6b20")
    ax_counts.set_xticks(x, labels, rotation=18, ha="right")
    ax_counts.set_title("A. Verified public-data expansion scale")
    ax_counts.set_ylabel("Count")
    ax_counts.legend(frameon=False)
    ax_counts.grid(True, axis="y", color="#edf2f7")

    show = summary.sort_values("global_R2", ascending=True)
    y = np.arange(len(show))
    ax_logo.barh(y, show["global_R2"], color=np.where(show["global_R2"] >= 0, "#2f855a", "#c53030"))
    ax_logo.axvline(0, color="#1a202c", linewidth=0.8)
    ax_logo.set_yticks(y, show["model"] + " / " + show["weighting"])
    ax_logo.set_title("B. R30 robust LOGO global R2")
    ax_logo.set_xlabel("R2")
    ax_logo.grid(True, axis="x", color="#edf2f7")

    res = resolution.copy()
    res["plot_label"] = res["requested_item"].str.replace("B_", "", regex=False).str.replace("A1_", "", regex=False)
    y2 = np.arange(len(res))
    colors = res["status"].map(
        {
            "verified_and_available": "#2f855a",
            "checked_no_new_companion_with_valid_target_beyond_existing_rows": "#d69e2e",
            "blocked_no_PEER_official_property_or_xml_link_found": "#718096",
            "not_added_no_verified_target": "#c53030",
        }
    ).fillna("#718096")
    ax_res.barh(y2, res["n_new_rows_added"], color=colors)
    ax_res.set_yticks(y2, res["plot_label"])
    ax_res.set_title("C. Requested increment resolution: new verified rows added")
    ax_res.set_xlabel("New verified public rows added")
    ax_res.grid(True, axis="x", color="#edf2f7")
    ax_res.text(
        0.01,
        -0.18,
        "Gray/yellow items were checked against public PEER/NISEE data but cannot be expanded without verified targets or property links.",
        transform=ax_res.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color="#4a5568",
    )

    fig.suptitle("R30 verified public campaign expansion and LOGO re-analysis", fontsize=13, fontweight="bold")
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(FIGURES / f"R30_verified_public_campaign_expansion.{ext}", bbox_inches="tight")
    plt.close(fig)


def write_report(
    counts: pd.DataFrame,
    summary: pd.DataFrame,
    resolution: pd.DataFrame,
    repair: pd.DataFrame,
    audit: pd.DataFrame,
) -> None:
    counts_rows = "\n".join(
        f"| {row.dataset} | {int(row.n_rows)} | {int(row.n_sources)} | {int(row.n_single_specimen_sources)} |"
        for row in counts.itertuples()
    )
    summary_rows = "\n".join(
        f"| {row.model} | {row.weighting} | {int(row.n_specimens)} | {int(row.n_campaigns)} | "
        f"{row.global_R2:.3f} | {row.global_MAE:.3f} | {int(row.single_specimen_campaigns)} |"
        for row in summary.itertuples()
    )
    res_rows = "\n".join(
        f"| {row.requested_item} | {row.status} | {int(row.n_rows_in_R30_all)} | "
        f"{int(row.n_new_rows_added)} | {row.failure_modes} |"
        for row in resolution.itertuples()
    )
    repair_summary = (
        repair.groupby("r30_repair_status")
        .size()
        .reset_index(name="n")
        .sort_values("r30_repair_status")
    )
    repair_rows = "\n".join(f"| {row.r30_repair_status} | {int(row.n)} |" for row in repair_summary.itertuples())
    failed_downloads = audit[~audit["download_status"].eq("ok")]
    failed_text = "none" if failed_downloads.empty else f"{len(failed_downloads)} public txfile/XML parse failures; see r30_public_txfile_download_parse_audit.csv"

    report = dedent(
        f"""\
        # R30 Verified Public Campaign Expansion

        Date: 2026-06-03

        ## What was done

        R30 replaces the previous planning-only expansion with a verified public-data expansion for the requested source families. The script downloaded PEER Structural Performance Database XML/data-link records, downloaded force-displacement `txfile` records from those public links, re-parsed displacement ductility with the existing yield-70 backbone rule, joined those records to PEER/NISEE official properties, and re-ran LOGO validation on the robust source set.

        Public source basis:

        - PEER Structural Performance Database public search/XML/data links.
        - PEER/NISEE official rectangular and spiral property tables already archived locally.
        - NIST official publication page for the NIST bridge-column source family was checked separately for report provenance.

        ## Dataset scale

        | Dataset | Rows | Sources | Single-specimen sources |
        |---|---:|---:|---:|
        {counts_rows}

        Download/parse failures: {failed_text}.

        ## R30 robust LOGO metrics

        | Model | Weighting | n | sources | global R2 | global MAE | single-source campaigns in LOGO |
        |---|---|---:|---:|---:|---:|---:|
        {summary_rows}

        ## Requested increment resolution

        | Requested item | Status | R30 rows | New rows added | Failure modes |
        |---|---|---:|---:|---|
        {res_rows}

        ## A2 target-repair outcome

        | Reparsed repair status | n rows |
        |---|---:|
        {repair_rows}

        The A2 target-repair rows were re-checked against public txfiles. Rows whose re-parsed positive-backbone ultimate displacement stayed non-positive or missing remain excluded; no target was filled without public-data support.

        ## Evidence boundary

        This R30 dataset is a real public-data expansion, but it changes the study from a compact 79-specimen diagnostic dataset to a much broader PEER-derived public expansion. It should be used either as a major revision/re-analysis package or as a supplement-backed expanded analysis. It should not be silently substituted into the already-clean R26 upload package without updating manuscript text, figures, tables, and claims.

        ## Generated files

        - `data/processed/rc_ml_dataset_r30_verified_public_expansion_all.csv`
        - `data/processed/rc_ml_dataset_r30_verified_public_expansion_robust.csv`
        - `results/r30_peer_public_xml_link_index.csv`
        - `results/r30_public_txfile_download_parse_audit.csv`
        - `results/r30_public_txfile_reparsed_features_all.csv`
        - `results/r30_new_verified_public_rows_added.csv`
        - `results/r30_verified_public_expansion_logo_global_metrics.csv`
        - `results/r30_requested_increment_resolution_table.csv`
        - `results/r30_a2_target_repair_reparsed_status.csv`
        - `figures/R30_verified_public_campaign_expansion.png/.pdf/.svg`
        """
    )
    (PROJECT / "R30_VERIFIED_PUBLIC_CAMPAIGN_EXPANSION.md").write_text(report, encoding="utf-8")
    (ROUNDS / "gate_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    props = r10.load_official_properties()
    print(f"Loaded official PEER/NISEE properties: {len(props)} rows")
    official_nos, focus_table = focus_official_numbers(props)
    print(f"Focus public official records to verify: {len(official_nos)} rows")
    index = build_public_xml_index(props, official_nos)
    print(f"Built public XML link index: {len(index)} focus rows")
    public_features, audit = build_public_features(props, index)
    print(f"Re-parsed public txfiles: {len(public_features)} rows")
    dataset_all, dataset_robust = build_verified_dataset(public_features)
    print(f"R30 all dataset: {len(dataset_all)} rows / {dataset_all['source_group'].nunique()} sources")
    print(f"R30 robust dataset: {len(dataset_robust)} rows / {dataset_robust['source_group'].nunique()} sources")
    pred, campaign, summary = run_logo_for_r30(dataset_robust)
    resolution = targeted_resolution_tables(public_features, dataset_all)
    repair = pd.read_csv(RESULTS / "r30_a2_target_repair_reparsed_status.csv")
    counts = pd.read_csv(RESULTS / "r30_verified_public_expansion_dataset_counts.csv")
    draw_figures(summary, counts, resolution)
    write_report(counts, summary, resolution, repair, audit)
    print("R30 verified public campaign expansion complete.")
    print(PROJECT / "R30_VERIFIED_PUBLIC_CAMPAIGN_EXPANSION.md")


if __name__ == "__main__":
    main()
