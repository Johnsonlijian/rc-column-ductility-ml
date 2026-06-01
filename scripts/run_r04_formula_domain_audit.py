"""R04 formula calibration-domain audit.

The audit distinguishes three things that had become blurred in earlier
drafts: (1) original model/object domains verified from primary sources,
(2) whether the current project table has the variables needed to classify
specimens against those domains, and (3) whether the implemented formula code
is source-faithful or only a stress-test surrogate.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from run_physics_constrained_ml import compute_features


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "rc_ml_dataset.csv"
RESULTS = ROOT / "results"
ROUND_DIR = ROOT / "rounds" / "R04_references_formula_figures_2026-06-01"
RESULTS.mkdir(exist_ok=True)
ROUND_DIR.mkdir(parents=True, exist_ok=True)


FORMULA_DOMAINS = [
    {
        "model": "Panagiotakos-Fardis (2001)",
        "primary_source": "ACI Structural Journal DOI 10.14359/10181",
        "source_url": "https://doi.org/10.14359/10181",
        "verified_object_domain": "RC members: beams, columns and walls; deformations at yielding and ultimate.",
        "verified_sample_domain": "Official abstract reports a database of more than 1000 tests; exact numerical calibration ranges were not available in the accessible official metadata.",
        "verified_numeric_ranges": "Not extractable from accessible official metadata; requires full-text/table extraction.",
        "required_variables_for_fair_use": "Member type, loading protocol/failure mode, yield and ultimate curvature/deformation definitions, plastic-hinge length assumptions, confinement, axial load, reinforcement and geometry variables.",
        "current_table_evaluability": "NOT_EVALUABLE_NUMERIC_DOMAIN_NOT_EXTRACTED",
        "current_code_status": "STRESS_TEST_SURROGATE_NOT_SOURCE_FAITHFUL_CERTIFIED",
        "fair_claim": "May be cited as a foundational deformation model; current pooled comparison must remain a stress test until full calibration ranges and formula definitions are re-extracted.",
    },
    {
        "model": "Elwood-Moehle (2005)",
        "primary_source": "Earthquake Spectra DOI 10.1193/1.1849774",
        "source_url": "https://doi.org/10.1193/1.1849774",
        "verified_object_domain": "RC columns with light transverse reinforcement; drift capacity at axial load failure.",
        "verified_sample_domain": "Official abstract reports calibration to 50 shear-critical columns and identifies axial load, transverse reinforcement and shear stress demand as key parameters.",
        "verified_numeric_ranges": "Not extractable from accessible official metadata; requires full-text/table extraction.",
        "required_variables_for_fair_use": "Failure mode/shear criticality, axial-load ratio, transverse reinforcement ratio definition, shear stress demand, drift-at-axial-failure definition, geometry.",
        "current_table_evaluability": "NOT_EVALUABLE_NUMERIC_DOMAIN_NOT_EXTRACTED",
        "current_code_status": "STRESS_TEST_SURROGATE_NOT_SOURCE_FAITHFUL_CERTIFIED",
        "fair_claim": "May be used to motivate drift-capacity mechanics; do not claim failure of the model inside its shear-critical calibration domain without full domain filtering.",
    },
    {
        "model": "Haselton et al. PEER 2007/03",
        "primary_source": "PEER Report 2007/03 official PDF/page",
        "source_url": "https://peer.berkeley.edu/publications/2007-03",
        "verified_object_domain": "Rectangular RC columns, symmetric longitudinal reinforcement, flexural and flexure-shear failures.",
        "verified_sample_domain": "255 PEER column tests selected from the PEER Structural Performance Database: 220 flexural and 35 flexure-shear tests.",
        "verified_numeric_ranges": "P/Agfc 0-0.7; P/Pb 0-2.0; Ls/H 1.5-6.0; fc 20-120 MPa; fy 340-520 MPa; rho_long 0.015-0.043; s/d 0.1-0.6; rho_sh 0.002-0.02.",
        "required_variables_for_fair_use": "Section type, failure mode, symmetric reinforcement, axial-load ratio, shear-span ratio, fc, fy, longitudinal reinforcement ratio, stirrup spacing ratio s/d and transverse reinforcement ratio rho_sh.",
        "current_table_evaluability": "PARTIALLY_EVALUABLE_AVAILABLE_VARIABLES_ONLY",
        "current_code_status": "STRESS_TEST_SURROGATE_NOT_SOURCE_FAITHFUL_CERTIFIED",
        "fair_claim": "Only a partial Haselton-domain screen is possible with the current table; missing failure mode, symmetric reinforcement, s/d and rho_sh prevent final in-domain classification.",
    },
    {
        "model": "ACI-style simplified ductility proxy",
        "primary_source": "ACI 318 provision used in local script not yet pinned to exact clause/table",
        "source_url": "",
        "verified_object_domain": "Not yet source-pinned.",
        "verified_sample_domain": "Not a calibrated predictive formula in the same sense as the three research models.",
        "verified_numeric_ranges": "Not applicable until the exact ACI provision and mapping from confinement requirement to ductility index are specified.",
        "required_variables_for_fair_use": "Exact ACI 318 edition, clause, confinement requirement, axial load level, section type and mapping rule to displacement ductility.",
        "current_table_evaluability": "NOT_EVALUABLE_SOURCE_NOT_PINNED",
        "current_code_status": "LOCAL_HEURISTIC_PROXY",
        "fair_claim": "Keep as a local code-inspired lower-complexity proxy, not as a named ACI empirical ductility formula.",
    },
]


HASELTON_RANGES = {
    "phys_axial_ratio": (0.0, 0.7, "P/Agfc"),
    "L_over_h": (1.5, 6.0, "Ls/H"),
    "fc_MPa": (20.0, 120.0, "fc MPa"),
    "fy_long_MPa": (340.0, 520.0, "fy MPa"),
    "rho_long": (0.015, 0.043, "longitudinal reinforcement ratio"),
}


def prepare_df() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    df = df[df["ductility_estimate"].notna() & (df["ductility_estimate"].astype(float) > 0)].copy()
    valid_groups = df["source_group"].value_counts()
    df = df[df["source_group"].isin(valid_groups[valid_groups >= 2].index)].copy()
    df = compute_features(df)
    return df


def classify_haselton(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        out_vars = []
        in_vars = []
        unavailable = ["failure_mode", "symmetric_reinforcement", "stirrup_spacing_ratio_s_over_d", "rho_sh_original_definition"]
        if str(r.get("section_type", "")).lower() != "rectangular":
            out_vars.append("section_type")
        else:
            in_vars.append("section_type")
        for col, (lo, hi, label) in HASELTON_RANGES.items():
            value = float(r[col])
            if lo <= value <= hi:
                in_vars.append(label)
            else:
                out_vars.append(f"{label}={value:.4g} outside [{lo}, {hi}]")
        rho_t = float(r.get("rho_trans", np.nan))
        rho_note = "rho_trans present but definition/unit does not map safely to Haselton rho_sh"
        if np.isfinite(rho_t) and rho_t > 0.2:
            rho_note += f"; value {rho_t:.4g} is too large for a fraction-style transverse ratio"
        if out_vars:
            status = "PARTIAL_OUT_OF_DOMAIN_OR_AMBIGUOUS"
        else:
            status = "PARTIAL_COMPATIBLE_MISSING_CRITICAL_FIELDS"
        rows.append(
            {
                "filename": r.get("filename", ""),
                "specimen_ref": r.get("specimen_ref", ""),
                "source_group": r.get("source_group", ""),
                "ductility_estimate": float(r.get("ductility_estimate", np.nan)),
                "haselton_partial_status": status,
                "available_in_domain_variables": "; ".join(in_vars),
                "available_out_or_ambiguous_variables": "; ".join(out_vars),
                "missing_critical_variables": "; ".join(unavailable),
                "rho_trans_unit_warning": rho_note,
            }
        )
    return pd.DataFrame(rows)


def variable_range_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cols = [
        ("fc_MPa", "Concrete strength, MPa"),
        ("fy_long_MPa", "Longitudinal steel yield, MPa"),
        ("rho_long", "Longitudinal reinforcement ratio"),
        ("rho_trans", "Transverse reinforcement ratio as stored"),
        ("phys_axial_ratio", "Axial-load ratio P/Agfc"),
        ("L_over_h", "Shear-span/aspect ratio proxy L/H"),
        ("ductility_estimate", "Observed displacement ductility"),
    ]
    for col, label in cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        rows.append(
            {
                "variable": col,
                "label": label,
                "n": int(s.size),
                "min": float(s.min()),
                "p25": float(s.quantile(0.25)),
                "median": float(s.median()),
                "p75": float(s.quantile(0.75)),
                "max": float(s.max()),
            }
        )
    return pd.DataFrame(rows)


def write_markdown(domain: pd.DataFrame, flags: pd.DataFrame, ranges: pd.DataFrame) -> None:
    counts = flags["haselton_partial_status"].value_counts().rename_axis("status").reset_index(name="n")
    rho_warning_n = int(flags["rho_trans_unit_warning"].str.contains("too large", regex=False).sum())
    lines = [
        "# R04 Formula Calibration-Domain Audit",
        "",
        "Date: 2026-06-01",
        "",
        "## Core Decision",
        "",
        "The empirical-formula comparison must remain a bounded stress test. The original source domains and the current local formula implementations are not yet aligned well enough for a universal formula-versus-ML claim.",
        "",
        "## Source-Domain Extraction",
        "",
        domain.to_markdown(index=False),
        "",
        "## Haselton Partial Domain Screen",
        "",
        counts.to_markdown(index=False),
        "",
        f"- Specimens with a fraction-style transverse-ratio warning: {rho_warning_n}.",
        "- No specimen is labelled fully `IN_DOMAIN` because failure mode, reinforcement symmetry, stirrup spacing ratio and source-defined transverse reinforcement ratio are not present in the current model-ready table.",
        "",
        "## Current Dataset Ranges",
        "",
        ranges.round(4).to_markdown(index=False),
        "",
        "## Fairness and Claim Boundary",
        "",
        "1. Panagiotakos-Fardis and Elwood-Moehle cannot yet be specimen-filtered from official open metadata alone; full-text table extraction is still required.",
        "2. Haselton can be screened only partially from available columns; the missing critical fields prevent an in-domain performance claim.",
        "3. The current formula functions in `scripts/run_physics_constrained_ml.py` should be called stress-test surrogates until each equation and input definition is re-implemented from the primary source.",
        "4. The manuscript may state that un-recalibrated formula surrogates perform poorly on the heterogeneous pooled table, but must not state that the original formulas fail within their calibration domains.",
        "",
        "## Full-Text Extraction Packet",
        "",
        "| Source | Required extraction before final formula benchmark |",
        "|---|---|",
        "| Panagiotakos-Fardis (2001) | exact equations, member/failure-mode subsets, variable definitions, numerical ranges or database table summaries |",
        "| Elwood-Moehle (2005) | 50-column database table, shear-critical inclusion rules, axial-load/shear-stress/transverse-reinforcement ranges, drift-capacity definition |",
        "| Haselton et al. PEER 2007/03 | map project columns to report variables: failure mode, reinforcement symmetry, s/d and rho_sh; then rerun in-domain subset |",
        "| ACI-style proxy | pin exact ACI 318 edition and clause; define whether it is a design requirement, not a predictive ductility model |",
    ]
    text = "\n".join(lines)
    (RESULTS / "r04_formula_domain_audit.md").write_text(text, encoding="utf-8")
    (ROUND_DIR / "formula_domain_audit.md").write_text(text, encoding="utf-8")


def main() -> None:
    df = prepare_df()
    domain = pd.DataFrame(FORMULA_DOMAINS)
    flags = classify_haselton(df)
    ranges = variable_range_table(df)
    domain.to_csv(RESULTS / "r04_formula_domain_audit.csv", index=False)
    domain.to_csv(ROUND_DIR / "formula_domain_audit.csv", index=False)
    flags.to_csv(RESULTS / "r04_formula_domain_specimen_flags.csv", index=False)
    flags.to_csv(ROUND_DIR / "formula_domain_specimen_flags.csv", index=False)
    ranges.to_csv(RESULTS / "r04_formula_dataset_ranges.csv", index=False)
    write_markdown(domain, flags, ranges)
    print(f"R04 formula-domain audit complete: {len(flags)} specimens screened")


if __name__ == "__main__":
    main()
