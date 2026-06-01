"""
Paper 4 — Merge PEER SPD property tables with hysteresis-derived targets.

Features: pre-test geometry/material only. Target: ductility_estimate from hysteresis.
Output: data/processed/rc_ml_dataset.csv
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from paths_paper4 import paper01_dir, ROOT

RECT_PROPS = (
    paper01_dir()
    / "data"
    / "external"
    / "EESD_phase2"
    / "cyclic"
    / "peer_spd"
    / "properties"
    / "rectangular_properties.txt"
)
SPIR_PROPS = (
    paper01_dir()
    / "data"
    / "external"
    / "EESD_phase2"
    / "cyclic"
    / "peer_spd"
    / "properties"
    / "spiral_properties.txt"
)
FEATURES_CSV = ROOT / "data" / "features" / "rc_hysteresis_features.csv"
OUT_CSV = ROOT / "data" / "processed" / "rc_ml_dataset.csv"


def _read_tsv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, sep="\t", encoding="utf-8", on_bad_lines="skip")
    df.columns = [c.strip() for c in df.columns]
    return df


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


def _num_series(raw) -> pd.Series:
    return pd.to_numeric(raw.astype(str).str.replace(",", ""), errors="coerce")


def parse_rectangular(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    name_col = "Specimen Name"
    out = pd.DataFrame(
        {
            "specimen_name_raw": df[name_col].astype(str),
            "section_type": "rectangular",
            "B_mm": _num_series(df["B (mm)"]),
            "H_mm": _num_series(df["H (mm)"]),
            "L_mm": _num_series(df["L (mm)"]),
            "fc_MPa": _num_series(df["f'c (MPa)"]),
            "fy_long_MPa": _num_series(df["fyl corner (MPa)"]),
            "rho_long": _num_series(df["Reinf Ratio"]),
            "rho_trans": _num_series(df["Vol Trans Reinf Ratio"]),
            "axial_load_kN": _num_series(df["Axial Load (kN)"]),
            "P_over_D": _num_series(df["P-D"]),
        }
    )
    out["D_eq_mm"] = (out["B_mm"] * out["H_mm"]) ** 0.5
    return out


def parse_spiral(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    name_col = "Specimen Name"
    l_use = "Lmeasured" if "Lmeasured" in df.columns else "Length"
    out = pd.DataFrame(
        {
            "specimen_name_raw": df[name_col].astype(str),
            "section_type": "spiral",
            "B_mm": _num_series(df["Diameter"]),
            "H_mm": _num_series(df["Diameter"]),
            "L_mm": _num_series(df[l_use]),
            "fc_MPa": _num_series(df["f'c"]),
            "fy_long_MPa": _num_series(df["fy Long Bars"]),
            "rho_long": _num_series(df["rho Long"]),
            "rho_trans": _num_series(df["rho Spiral"]),
            "axial_load_kN": _num_series(df["P"]),
            "P_over_D": _num_series(df["P-D"]),
        }
    )
    out["D_eq_mm"] = out["B_mm"]
    return out


def source_group_from_ref(ref: str) -> str:
    s = str(ref)
    y = re.search(r"(19\d{2}|20\d{2})", s)
    year = y.group(1) if y else "na"
    first = s.split(",")[0].strip()
    lead = first.split()[0] if first else "unk"
    lead = re.sub(r"[^A-Za-z]", "", lead)[:20].lower() or "unk"
    return f"{lead}_{year}"


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Merge PEER properties with hysteresis features.")
    ap.add_argument(
        "--features",
        type=str,
        default=None,
        help="Input hysteresis features CSV (default: data/features/rc_hysteresis_features.csv).",
    )
    ap.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output merged dataset CSV (default: data/processed/rc_ml_dataset.csv).",
    )
    args = ap.parse_args()
    feat_path = Path(args.features) if args.features else FEATURES_CSV
    out_csv = Path(args.out) if args.out else OUT_CSV

    print("=== merge_rc_for_ml ===\n")
    if not feat_path.exists():
        print(f"Missing {feat_path}; run extract_peer_spd.py first.")
        sys.exit(1)

    rect_df = parse_rectangular(_read_tsv(RECT_PROPS))
    spir_df = parse_spiral(_read_tsv(SPIR_PROPS))
    props = pd.concat([rect_df, spir_df], ignore_index=True)
    props["canon_key"] = props["specimen_name_raw"].map(canonical_specimen_key)
    props["peer_unit_id"] = props["specimen_name_raw"].map(peer_long_id)

    feat = pd.read_csv(feat_path)
    feat["canon_key"] = feat["specimen_ref"].map(canonical_specimen_key)
    feat["peer_unit_id"] = feat["specimen_ref"].map(peer_long_id)
    feat["stem_id"] = feat["filename"].str.replace(r"\.txt$", "", regex=True)

    merged_rows = []
    for _, row in feat.iterrows():
        ck = row["canon_key"]
        pid = row["peer_unit_id"]
        sid = str(row["stem_id"])
        m = props[props["canon_key"] == ck]
        if len(m) == 0 and sid.isdigit() and len(sid) >= 5:
            m = props[props["peer_unit_id"] == sid]
        if len(m) == 0 and pid:
            m = props[props["peer_unit_id"] == str(pid)]
        if len(m) == 0:
            continue
        p0 = m.iloc[0]
        merged_rows.append(
            {
                "filename": row["filename"],
                "specimen_ref": row["specimen_ref"],
                "section_type": row["section_type"],
                "ductility_estimate": row["ductility_estimate"],
                "cum_energy": row["cum_energy"],
                "n_data_points": row["n_data_points"],
                "B_mm": p0["B_mm"],
                "H_mm": p0["H_mm"],
                "D_eq_mm": p0["D_eq_mm"],
                "L_mm": p0["L_mm"],
                "fc_MPa": p0["fc_MPa"],
                "fy_long_MPa": p0["fy_long_MPa"],
                "rho_long": p0["rho_long"],
                "rho_trans": p0["rho_trans"],
                "axial_load_kN": p0["axial_load_kN"],
                "P_over_D": p0["P_over_D"],
                "specimen_name_props": p0["specimen_name_raw"],
            }
        )

    out = pd.DataFrame(merged_rows)
    out["source_group"] = out["specimen_ref"].map(source_group_from_ref)
    out["L_over_h"] = out["L_mm"] / out["H_mm"].replace(0, np.nan)
    out["aspect_BH"] = out["B_mm"] / out["H_mm"].replace(0, np.nan)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    print(f"Merged rows: {len(out)} / {len(feat)} hysteresis records")
    print(f"Unique source_group: {out['source_group'].nunique()}")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
