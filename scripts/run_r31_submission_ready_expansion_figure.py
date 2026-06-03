from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
ROUND = ROOT / "rounds" / "R31_submission_final_audit_2026-06-03"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "figure.dpi": 180,
        "savefig.dpi": 300,
        "legend.frameon": False,
    }
)


COLORS = {
    "ink": "#111827",
    "muted": "#5b6472",
    "grid": "#e5e7eb",
    "blue": "#2f6f9f",
    "orange": "#d97706",
    "green": "#2f855a",
    "red": "#c53030",
    "slate": "#64748b",
    "pale": "#f8fafc",
}


DATASET_LABELS = {
    "R26 target-valid audit chain": "Prior audit\nvalid targets",
    "R26 robust LOGO baseline": "Prior robust\nLOGO set",
    "R30 target-valid verified public expansion": "Verified public\nvalid targets",
    "R30 robust LOGO analysis set": "Verified robust\nLOGO set",
    "New verified public rows added": "New verified\nrows",
}


MODEL_LABELS = {
    ("ElasticNet alpha0.5", "campaign_balanced"): "ElasticNet, campaign balanced",
    ("Lasso alpha1", "campaign_balanced"): "Lasso, campaign balanced",
    ("Lasso alpha1", "specimen_weighted"): "Lasso, specimen weighted",
    ("HistGBDT regularized", "campaign_balanced"): "Regularized HistGBDT",
    ("Ridge alpha10", "campaign_balanced"): "Ridge, campaign balanced",
    ("Ridge alpha10", "specimen_weighted"): "Ridge, specimen weighted",
    ("Dummy mean", "campaign_balanced"): "Dummy mean, campaign balanced",
    ("Dummy mean", "specimen_weighted"): "Dummy mean, specimen weighted",
}


SOURCE_LABELS = {
    "A1_imai_1986": "Imai et al. (1986)",
    "A1_arakawa_1982": "Arakawa et al. (1982)",
    "A1_chai_1991": "Chai et al. (1991)",
    "A1_nist_na": "NIST bridge-column family",
    "B_wight_sozen_1973": "Wight and Sozen (1973)",
    "B_mo_wang_2000": "Mo and Wang (2000)",
    "B_thompson_wallace_1994": "Thompson and Wallace (1994)",
    "B_zhou_1987_bonus": "Zhou et al. (1987)",
}


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    counts = pd.read_csv(RESULTS / "r30_verified_public_expansion_dataset_counts.csv")
    metrics = pd.read_csv(RESULTS / "r30_verified_public_expansion_logo_global_metrics.csv")
    requests = pd.read_csv(RESULTS / "r30_requested_increment_resolution_table.csv")
    repairs = pd.read_csv(RESULTS / "r30_a2_target_repair_reparsed_status.csv")
    return counts, metrics, requests, repairs


def draw_dataset_scale(ax: plt.Axes, counts: pd.DataFrame) -> None:
    labels = [DATASET_LABELS.get(v, v) for v in counts["dataset"]]
    x = np.arange(len(counts))
    width = 0.38
    ax.bar(x - width / 2, counts["n_rows"], width=width, color=COLORS["blue"], label="specimens")
    ax.bar(x + width / 2, counts["n_sources"], width=width, color=COLORS["orange"], label="source domains")
    for xi, row in zip(x, counts.itertuples(index=False)):
        if int(row.n_single_specimen_sources) > 0:
            ax.text(
                xi,
                max(row.n_rows, row.n_sources) + 4,
                f"{int(row.n_single_specimen_sources)} single-source probes",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=COLORS["muted"],
            )
    ax.set_title("A. Verified public-data expansion scale", loc="left", fontsize=10.5, weight="bold")
    ax.set_ylabel("Count")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylim(0, max(counts["n_rows"]) * 1.20)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.6)
    ax.legend(ncol=2, loc="upper left")


def draw_logo_metrics(ax: plt.Axes, metrics: pd.DataFrame) -> None:
    metrics = metrics.copy()
    metrics["label"] = [
        MODEL_LABELS.get((row.model, row.weighting), f"{row.model}, {row.weighting}")
        for row in metrics.itertuples(index=False)
    ]
    metrics = metrics.sort_values("global_R2", ascending=True)
    y = np.arange(len(metrics))
    colors = [COLORS["green"] if v >= 0 else COLORS["red"] for v in metrics["global_R2"]]
    ax.barh(y, metrics["global_R2"], color=colors, height=0.68)
    ax.axvline(0, color=COLORS["ink"], linewidth=0.9)
    for yi, r2, mae in zip(y, metrics["global_R2"], metrics["global_MAE"]):
        xpos = r2 + 0.008 if r2 >= 0 else 0.008
        ax.text(xpos, yi, f"$R^2$={r2:+.3f}, MAE={mae:.2f}", va="center", ha="left", fontsize=7.1, color=COLORS["ink"])
    ax.set_yticks(y)
    ax.set_yticklabels(metrics["label"])
    ax.set_xlabel(r"Global LOGO $R^2$ on 111 specimens / 19 source domains")
    ax.set_title("B. Expanded robust LOGO check", loc="left", fontsize=10.5, weight="bold")
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.6)
    ax.set_xlim(-0.13, 0.31)


def draw_resolution(ax: plt.Axes, requests: pd.DataFrame) -> None:
    req = requests.copy()
    req["label"] = req["requested_item"].map(SOURCE_LABELS).fillna(req["requested_item"])
    order = [
        "B_wight_sozen_1973",
        "B_mo_wang_2000",
        "B_zhou_1987_bonus",
        "A1_nist_na",
        "A1_chai_1991",
        "A1_arakawa_1982",
        "A1_imai_1986",
        "B_thompson_wallace_1994",
    ]
    req["_order"] = req["requested_item"].apply(lambda x: order.index(x) if x in order else 999)
    req = req.sort_values("_order", ascending=True)
    y = np.arange(len(req))
    colors = []
    hatches = []
    for status in req["status"]:
        if status == "verified_and_available":
            colors.append(COLORS["green"])
            hatches.append("")
        elif status.startswith("checked_no_new"):
            colors.append(COLORS["slate"])
            hatches.append("//")
        else:
            colors.append("#d1d5db")
            hatches.append("xx")
    bars = ax.barh(y, req["n_new_rows_added"], color=colors, height=0.68, edgecolor="white", linewidth=0.8)
    for bar, hatch in zip(bars, hatches):
        bar.set_hatch(hatch)
    for yi, row in enumerate(req.itertuples(index=False)):
        note = ""
        if row.status == "verified_and_available":
            note = f"+{int(row.n_new_rows_added)} rows; {row.failure_modes}"
        elif str(row.status).startswith("checked_no_new"):
            note = "checked; no extra valid target"
        else:
            note = "blocked: no official public link/property match"
        ax.text(max(row.n_new_rows_added, 0) + 0.15, yi, note, va="center", ha="left", fontsize=7.1, color=COLORS["ink"])
    ax.set_yticks(y)
    ax.set_yticklabels(req["label"])
    ax.invert_yaxis()
    ax.set_xlabel("New verified rows admitted under the pre-specified target rule")
    ax.set_title("C. Requested source-family resolution", loc="left", fontsize=10.5, weight="bold")
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.6)
    ax.set_xlim(0, max(15, req["n_new_rows_added"].max() + 4))


def draw_target_repair(ax: plt.Axes, repairs: pd.DataFrame) -> None:
    total = len(repairs)
    admitted = int((repairs["r30_repair_status"] != "still_unusable_reparsed_target_missing_or_nonpositive").sum())
    excluded = total - admitted
    ax.bar([0], [excluded], color=COLORS["slate"], width=0.55, label="excluded")
    ax.bar([1], [admitted], color=COLORS["green"], width=0.55, label="admitted")
    ax.text(0, excluded - 2.2, f"{excluded} excluded", ha="center", va="top", weight="bold", color="white")
    ax.text(1, 2.0, f"{admitted} admitted", ha="center", va="bottom", weight="bold", color=COLORS["ink"])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["same-rule\nexclusion", "same-rule\nadmission"])
    ax.set_ylim(0, max(40, total + 4))
    ax.set_ylabel("Target-repair candidates")
    ax.set_title("D. Target consistency gate", loc="left", fontsize=10.5, weight="bold")
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.6)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    ROUND.mkdir(parents=True, exist_ok=True)
    counts, metrics, requests, repairs = load_inputs()

    fig = plt.figure(figsize=(12.2, 8.4), constrained_layout=False)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.16, 1.18], height_ratios=[1.0, 1.12], wspace=0.46, hspace=0.56)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    draw_dataset_scale(ax_a, counts)
    draw_logo_metrics(ax_b, metrics)
    draw_resolution(ax_c, requests)
    draw_target_repair(ax_d, repairs)

    fig.suptitle(
        "Verified public campaign expansion preserves the source-domain transfer boundary",
        fontsize=13.0,
        weight="bold",
        y=0.985,
    )
    fig.text(
        0.02,
        0.018,
        "All rows come from public PEER/NISEE records and public force-displacement links; unavailable or rule-inconsistent rows remain excluded.",
        fontsize=7.7,
        color=COLORS["muted"],
    )

    out_base = FIGURES / "R31_verified_public_campaign_expansion_submission_ready"
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(out_base.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)

    report = ROUND / "figure_note.md"
    report.write_text(
        "\n".join(
            [
                "# R31 verified public campaign expansion figure",
                "",
                "Generated submission-facing Fig. 9 from real R30 public-data expansion outputs.",
                "",
                "- Removed internal round labels from the figure title and panel labels.",
                "- Replaced source-family underscores with readable literature names.",
                "- Separated verified additions, checked-no-new-companion sources, blocked sources and target-repair exclusions.",
                "- Preserved the conservative evidence boundary: 32 new verified rows added; 36 target-repair candidates remain excluded under the pre-specified rule.",
                "",
                f"Output base: `{out_base}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(out_base)


if __name__ == "__main__":
    main()
