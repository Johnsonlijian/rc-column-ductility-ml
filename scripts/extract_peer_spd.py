"""
Paper 4 — Extract and parse PEER SPD RC column hysteresis data.

Reads all .txt files from PEER SPD (rectangular + spiral),
extracts: reference, peak force, peak displacement, ductility,
cumulative energy, backbone curve points.

Output: data/features/rc_hysteresis_features.csv
"""
import sys, pathlib, re
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
try:
    from paths_paper4 import phase2_dir

    EESD_ROOT = phase2_dir()
except ImportError:
    EESD_ROOT = ROOT.parent / "2-Paper02-ES刚投_易损性安全系数-手稿与数据"

RECT_DIR = EESD_ROOT / "data" / "external" / "peer_spd" / "rectangular" / "txfiles"
SPIR_DIR = EESD_ROOT / "data" / "external" / "peer_spd" / "spiral" / "txfiles"
OUT_CSV = ROOT / "data" / "features" / "rc_hysteresis_features.csv"


def parse_hysteresis_file(filepath, yield_ratio: float = 0.7):
    """Parse a single PEER SPD hysteresis txt file.

    Returns dict with: specimen_ref, n_points, and extracted features.
    Returns None if parsing fails.
    """
    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except Exception:
        return None

    if len(lines) < 4:
        return None

    ref_line = lines[0].strip().strip('"').strip("'")

    try:
        n_points = int(lines[1].strip())
    except ValueError:
        n_points = None

    data_lines = []
    for line in lines[2:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                x, y = float(parts[0]), float(parts[1])
                data_lines.append((x, y))
            except ValueError:
                continue

    if len(data_lines) < 10:
        return None

    disp = np.array([d[0] for d in data_lines])
    force = np.array([d[1] for d in data_lines])

    peak_force_pos = np.max(force) if np.any(force > 0) else 0
    peak_force_neg = np.min(force) if np.any(force < 0) else 0
    peak_disp_pos = np.max(disp) if np.any(disp > 0) else 0
    peak_disp_neg = np.min(disp) if np.any(disp < 0) else 0

    if len(disp) > 1:
        # NumPy 2.0+: np.trapz removed; use trapezoid
        energy = np.trapezoid(force, disp) if hasattr(np, "trapezoid") else np.trapz(force, disp)
    else:
        energy = 0
    cum_energy = np.sum(np.abs(np.diff(disp) * (force[:-1] + force[1:]) / 2))

    # Backbone extraction (envelope of positive and negative peaks per cycle)
    pos_peaks_f = []
    pos_peaks_d = []
    for i in range(1, len(force) - 1):
        if force[i] > force[i-1] and force[i] > force[i+1] and force[i] > 0:
            pos_peaks_f.append(force[i])
            pos_peaks_d.append(disp[i])

    if len(pos_peaks_f) >= 2:
        backbone_peak_f = np.max(pos_peaks_f)
        backbone_peak_d = pos_peaks_d[np.argmax(pos_peaks_f)]
        backbone_ult_d = pos_peaks_d[-1] if len(pos_peaks_d) > 0 else np.nan

        yr = float(yield_ratio)
        if not (0.3 <= yr <= 0.95):
            yr = 0.7
        yield_idx = 0
        for j, f in enumerate(pos_peaks_f):
            if f >= yr * backbone_peak_f:
                yield_idx = j
                break
        backbone_yield_d = pos_peaks_d[yield_idx] if yield_idx < len(pos_peaks_d) else np.nan
        backbone_yield_f = pos_peaks_f[yield_idx] if yield_idx < len(pos_peaks_f) else np.nan

        if backbone_yield_d > 0 and backbone_ult_d > 0:
            ductility = backbone_ult_d / backbone_yield_d
        else:
            ductility = np.nan
    else:
        backbone_peak_f = peak_force_pos
        backbone_peak_d = peak_disp_pos
        backbone_yield_d = np.nan
        backbone_yield_f = np.nan
        backbone_ult_d = np.nan
        ductility = np.nan

    return {
        "filename": filepath.name,
        "specimen_ref": ref_line,
        "section_type": "unknown",
        "n_data_points": len(data_lines),
        "peak_force_pos": peak_force_pos,
        "peak_force_neg": peak_force_neg,
        "peak_disp_pos": peak_disp_pos,
        "peak_disp_neg": peak_disp_neg,
        "cum_energy": cum_energy,
        "backbone_yield_disp": backbone_yield_d,
        "backbone_yield_force": backbone_yield_f,
        "backbone_peak_force": backbone_peak_f,
        "backbone_peak_disp": backbone_peak_d,
        "backbone_ult_disp": backbone_ult_d,
        "ductility_estimate": ductility,
    }


def extract_author_year(ref_str):
    """Try to extract author surname and year from reference string."""
    year_match = re.search(r'(19\d{2}|20\d{2})', ref_str)
    year = int(year_match.group()) if year_match else None

    parts = ref_str.split(",")
    author = parts[0].strip().strip('"') if parts else ref_str[:30]

    return author, year


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Extract PEER SPD hysteresis features.")
    ap.add_argument(
        "--yield-ratio",
        type=float,
        default=0.7,
        help="Fraction of backbone peak force used as yield threshold (default 0.7).",
    )
    ap.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output CSV path (default: data/features/rc_hysteresis_features.csv).",
    )
    args = ap.parse_args()
    out_path = pathlib.Path(args.out) if args.out else OUT_CSV
    yield_ratio = float(args.yield_ratio)

    all_records = []

    for section_type, spd_dir in [("rectangular", RECT_DIR), ("spiral", SPIR_DIR)]:
        if not spd_dir.exists():
            print(f"WARNING: {spd_dir} not found, skipping")
            continue

        txt_files = sorted(spd_dir.glob("*.txt"))
        print(f"Processing {len(txt_files)} {section_type} files from {spd_dir.name}/")

        for f in txt_files:
            record = parse_hysteresis_file(f, yield_ratio=yield_ratio)
            if record is not None:
                record["section_type"] = section_type
                author, year = extract_author_year(record["specimen_ref"])
                record["author"] = author
                record["year"] = year
                all_records.append(record)

    df = pd.DataFrame(all_records)
    print(f"\nTotal parsed: {len(df)} specimens")
    print(f"  Rectangular: {(df['section_type']=='rectangular').sum()}")
    print(f"  Spiral: {(df['section_type']=='spiral').sum()}")
    print(f"  Valid ductility: {df['ductility_estimate'].notna().sum()}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, float_format="%.4f")
    print(f"\nSaved to {out_path} (yield_ratio={yield_ratio})")

    print("\n=== Summary Statistics ===")
    for col in ["peak_force_pos", "backbone_peak_force", "ductility_estimate", "cum_energy"]:
        valid = df[col].dropna()
        if len(valid) > 0:
            print(f"  {col}: mean={valid.mean():.2f}, std={valid.std():.2f}, "
                  f"range=[{valid.min():.2f}, {valid.max():.2f}], n={len(valid)}")


if __name__ == "__main__":
    main()
