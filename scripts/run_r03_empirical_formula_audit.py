"""
R03 empirical-formula stress-test and domain-audit scaffold.

The figure and tables generated here use the real project dataset and the
formula implementations already present in run_physics_constrained_ml.py.
They do not certify that the formulas are being used inside their original
calibration domains; that literature check remains a separate gate.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from run_physics_constrained_ml import (
    aci318_ductility,
    compute_features,
    empirical_elwood_moehle,
    empirical_haselton,
    empirical_panagiotakos_fardis,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "rc_ml_dataset.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "upgraded_figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 7.2,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
    }
)


FORMULAS = {
    "Panagiotakos-Fardis": empirical_panagiotakos_fardis,
    "Elwood-Moehle": empirical_elwood_moehle,
    "Haselton CP": empirical_haselton,
    "ACI 318 simplified": aci318_ductility,
}


def metric_row(name: str, observed: np.ndarray, predicted: np.ndarray) -> dict:
    mask = np.isfinite(observed) & np.isfinite(predicted) & (observed > 0) & (predicted > 0)
    y = observed[mask]
    p = predicted[mask]
    ratio = p / y
    return {
        "formula": name,
        "n": int(mask.sum()),
        "r2": float(r2_score(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
        "median_pred_obs_ratio": float(np.median(ratio)),
        "mean_pred_obs_ratio": float(np.mean(ratio)),
        "p10_ratio": float(np.percentile(ratio, 10)),
        "p90_ratio": float(np.percentile(ratio, 90)),
    }


def observed_ranges(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        ("fc_MPa", "Concrete strength, MPa"),
        ("fy_long_MPa", "Long. steel yield, MPa"),
        ("rho_long", "Long. reinforcement ratio"),
        ("rho_trans", "Trans. reinforcement ratio"),
        ("phys_axial_ratio", "Axial-load ratio"),
        ("phys_shear_span", "Shear-span ratio"),
        ("phys_confinement", "Confinement index"),
        ("ductility_estimate", "Observed ductility"),
    ]
    rows = []
    for col, label in cols:
        s = df[col].astype(float).dropna()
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


def write_domain_note(ranges: pd.DataFrame, metrics: pd.DataFrame) -> None:
    path = RESULTS / "r03_empirical_formula_domain_audit.md"
    lines = [
        "# R03 Empirical Formula Domain Audit Scaffold",
        "",
        "Date: 2026-06-01",
        "",
        "## Decision",
        "",
        "This is a real-data stress test using the current 79 labelled PEER-derived specimens and the formula implementations in `scripts/run_physics_constrained_ml.py`. It is not yet a final calibration-domain audit because the original formula calibration ranges have not been re-extracted from the source papers.",
        "",
        "Submission-facing wording must therefore remain bounded: the formulas perform poorly when applied as un-recalibrated stress-test baselines to the heterogeneous pooled dataset, but the manuscript must not claim that they universally fail inside their intended domains.",
        "",
        "## Stress-Test Metrics",
        "",
        metrics.round(4).to_markdown(index=False),
        "",
        "## Observed Dataset Ranges",
        "",
        ranges.round(4).to_markdown(index=False),
        "",
        "## Remaining Gate",
        "",
        "Extract the original calibration variables and ranges from Panagiotakos-Fardis (2001), Elwood-Moehle (2005), Haselton/PEER reports, and the ACI provision being used. Then label each specimen as in-domain, boundary, out-of-domain, or not-evaluable before making any formula-versus-ML claim.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    df = pd.read_csv(DATA)
    df = df[df["ductility_estimate"].notna() & (df["ductility_estimate"].astype(float) > 0)].copy()
    valid_groups = df["source_group"].value_counts()
    df = df[df["source_group"].isin(valid_groups[valid_groups >= 2].index)].copy()
    df = compute_features(df)
    y = df["ductility_estimate"].to_numpy(dtype=float)

    pred = df[["filename", "specimen_ref", "source_group", "ductility_estimate"]].copy()
    metric_rows = []
    for name, func in FORMULAS.items():
        values = np.asarray(func(df), dtype=float)
        pred[name] = values
        metric_rows.append(metric_row(name, y, values))
    metrics = pd.DataFrame(metric_rows).sort_values("r2", ascending=False)
    ranges = observed_ranges(df)

    pred.to_csv(RESULTS / "r03_empirical_formula_stress_test_predictions.csv", index=False)
    metrics.to_csv(RESULTS / "r03_empirical_formula_stress_test_metrics.csv", index=False)
    ranges.to_csv(RESULTS / "r03_observed_dataset_ranges_for_formula_audit.csv", index=False)
    write_domain_note(ranges, metrics)

    colors = {
        "Panagiotakos-Fardis": "#d95f02",
        "Elwood-Moehle": "#7570b3",
        "Haselton CP": "#1b9e77",
        "ACI 318 simplified": "#4c78a8",
    }
    short = {
        "Panagiotakos-Fardis": "P-F\n2001",
        "Elwood-Moehle": "E-M\n2005",
        "Haselton CP": "Haselton\nCP",
        "ACI 318 simplified": "ACI\nsimp.",
    }

    fig = plt.figure(figsize=(7.4, 5.45))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 0.88], hspace=0.46, wspace=0.40)

    ax0 = fig.add_subplot(gs[0, 0])
    lim_low = max(0.5, np.nanmin(y) * 0.8)
    lim_high = max(np.nanmax(y), np.nanmax(pred[list(FORMULAS)].to_numpy(dtype=float))) * 1.1
    lim_high = min(lim_high, 120)
    for name in FORMULAS:
        p = pred[name].to_numpy(dtype=float)
        ax0.scatter(y, p, s=16, alpha=0.58, color=colors[name], label=name, edgecolor="white", lw=0.25)
    ax0.plot([lim_low, lim_high], [lim_low, lim_high], color="#222222", lw=0.8, ls="--")
    ax0.set_xscale("log")
    ax0.set_yscale("log")
    ax0.set_xlim(lim_low, lim_high)
    ax0.set_ylim(lim_low, lim_high)
    ax0.set_xlabel("Observed displacement ductility")
    ax0.set_ylabel("Formula estimate")
    ax0.set_title("a  Real-data stress test", loc="left", fontweight="bold")
    ax0.legend(fontsize=5.7, loc="lower right")
    ax0.grid(True, which="both", color="#d9dde3", lw=0.4, alpha=0.8)

    ax1 = fig.add_subplot(gs[0, 1])
    ratios = [pred[name].to_numpy(dtype=float) / y for name in FORMULAS]
    positions = np.arange(len(FORMULAS))
    parts = ax1.violinplot(ratios, positions=positions, showmedians=True, widths=0.78)
    for body, name in zip(parts["bodies"], FORMULAS):
        body.set_facecolor(colors[name])
        body.set_edgecolor("white")
        body.set_alpha(0.55)
    for key in ["cbars", "cmins", "cmaxes", "cmedians"]:
        parts[key].set_color("#333333")
        parts[key].set_linewidth(0.8)
    ax1.axhline(1, color="#222222", lw=0.8, ls="--")
    ax1.set_yscale("log")
    ax1.set_xticks(positions)
    ax1.set_xticklabels([short[x] for x in FORMULAS], fontsize=6.0)
    ax1.set_ylabel("Prediction / observation ratio")
    ax1.set_title("b  Prediction bias", loc="left", fontweight="bold")
    ax1.grid(axis="y", which="both", color="#d9dde3", lw=0.4, alpha=0.8)

    ax2 = fig.add_subplot(gs[1, 0])
    m = metrics.sort_values("r2")
    yp = np.arange(len(m))
    ax2.hlines(yp, 0, m["r2"], color="#b7c0ca", lw=1.1)
    ax2.scatter(m["r2"], yp, s=36, color=[colors[x] for x in m["formula"]], edgecolor="white", lw=0.5)
    ax2.axvline(0, color="#222222", lw=0.8)
    ax2.set_yticks(yp)
    ax2.set_yticklabels([short[x] for x in m["formula"]], fontsize=6.2)
    ax2.set_xscale("symlog", linthresh=1)
    ax2.set_xlabel("R2 on current pooled dataset (symlog)")
    ax2.set_title("c  Full-pool R2 is poor", loc="left", fontweight="bold")
    ax2.grid(axis="x", color="#d9dde3", lw=0.4, alpha=0.8)

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis("off")
    text = (
        "Fair-comparison boundary\n"
        "Current result: real-data stress test only.\n\n"
        "Not yet allowed:\n"
        "- universal formula failure\n"
        "- ML superiority inside formula domains\n"
        "- claims about formula calibration ranges\n\n"
        "Next gate:\n"
        "verify each formula's original calibration\n"
        "domain and recompute in-domain subsets."
    )
    ax3.text(
        0.02,
        0.98,
        text,
        va="top",
        ha="left",
        fontsize=7.4,
        linespacing=1.25,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f4f6f8", edgecolor="#d1d7de", lw=0.7),
    )

    fig.suptitle("Formula baselines remain stress tests until calibration domains are verified", y=0.99, fontsize=10, fontweight="bold")
    for ext in ["png", "pdf"]:
        fig.savefig(FIGURES / f"R03_empirical_formula_stress_test_realdata.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
