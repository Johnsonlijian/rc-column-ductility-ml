"""
Paper 4 — Supplementary high-end diagnostics (ICC, LASSO, bootstrap ΔR², nested CV, SHAP).

Run from Paper04 root after main ML + extended analyses:
  python scripts/run_supplementary_diagnostics.py

Options:
  --bootstrap-reps N   (default 1000)
  --skip-bootstrap
  --skip-nested
  --skip-shap
  --skip-lasso
  --skip-icc
  --include-shap-beeswarm  (writes non-OOF SHAP beeswarm to results/figures/optional/)

Merges compact summaries into results/rc_delta_r2.json under `supplementary_diagnostics`.
Uses **HistGradientBoostingRegressor** (`hgb`) for bootstrap and nested CV / SHAP; matches the manuscript headline path.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

# Avoid sklearn parallel UserWarning spam (LassoCV) flooding logs on long runs
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*", category=UserWarning)

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LassoCV
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_rc_ml_analysis import (  # noqa: E402
    N_SPLITS,
    RANDOM_STATE,
    DATA_CSV,
    _impute_train_median,
    compute_metrics,
    load_modeling_frame,
    run_xgboost_oof,
)
from figure_style_paper4 import (  # noqa: E402
    add_panel_letter,
    apply_sci_figure_style,
    feature_name_to_label,
    save_fig_both,
)

RESULTS = ROOT / "results"
FIG = RESULTS / "figures"

# Nested-CV grid (small: n=79)
NESTED_PARAM_GRID = [(4, 0.05), (6, 0.05), (6, 0.08), (8, 0.05)]


def _make_hgb(max_depth: int, learning_rate: float, random_state: int = 42) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_depth=max_depth,
        learning_rate=learning_rate,
        max_iter=400,
        l2_regularization=1.0,
        random_state=random_state,
    )


def compute_icc1_random_ratings(y: np.ndarray, group_ids: np.ndarray) -> dict:
    """ICC(1) one-way random effects (McGraw & Wong style ANOVA decomposition)."""
    d = pd.DataFrame({"y": y.astype(float), "g": group_ids.astype(str)})
    grp = d.groupby("g", observed=True)["y"]
    n = len(y)
    k = int(grp.ngroups)
    grand = float(y.mean())
    ssb = float(sum(len(x) * (float(x.mean()) - grand) ** 2 for _, x in grp if len(x) > 0))
    ssw = float(sum(float(((x - x.mean()) ** 2).sum()) for _, x in grp if len(x) > 0))
    df_b = k - 1
    df_w = n - k
    if df_b <= 0 or df_w <= 0:
        return {"ICC1": float("nan"), "n_groups": k, "n": n, "note": "degenerate ANOVA"}
    msb = ssb / df_b
    msw = ssw / df_w
    sizes = grp.size().values.astype(float)
    n0 = float((n - (sizes**2).sum() / n) / (k - 1)) if k > 1 else n / k
    icc = (msb - msw) / (msb + (n0 - 1) * msw) if (msb + (n0 - 1) * msw) != 0 else float("nan")
    return {
        "ICC1": float(icc),
        "MS_between": float(msb),
        "MS_within": float(msw),
        "n_groups": int(k),
        "n": int(n),
        "n0_harmonic": float(n0),
    }


def run_lasso_scaled_oof(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series | None,
    cv_type: str,
    n_splits: int,
    random_state: int = 42,
) -> np.ndarray:
    """LassoCV on training folds with StandardScaler (train-only statistics)."""
    if cv_type == "random":
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        split_iter = cv.split(X)
    else:
        n_g = groups.nunique()
        splits = min(n_splits, n_g)
        cv = GroupKFold(n_splits=splits)
        split_iter = cv.split(X, y, groups)

    oof = np.full(len(y), np.nan)
    for tr, te in split_iter:
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        X_tr, X_te = _impute_train_median(X_tr, X_te)
        y_tr, y_te = y.iloc[tr], y.iloc[te]
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "lasso",
                    LassoCV(
                        cv=min(3, max(2, len(tr) // 3)),
                        random_state=random_state,
                        max_iter=20000,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        pipe.fit(X_tr, y_tr)
        oof[te] = pipe.predict(X_te)
    return oof


def nested_cv_oof(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    protocol: str,
    outer_splits: int,
    random_state: int,
) -> tuple[np.ndarray, list[tuple[int, float]]]:
    """
    Outer K-fold; inner search over NESTED_PARAM_GRID using inner CV on each outer-training set.
    Returns OOF predictions and list of best (max_depth, lr) per outer fold.
    """
    rs = random_state
    if protocol == "random":
        outer_cv = KFold(n_splits=outer_splits, shuffle=True, random_state=rs)
        outer_iter = outer_cv.split(X)
    else:
        n_g = groups.nunique()
        osplits = min(outer_splits, n_g)
        outer_cv = GroupKFold(n_splits=osplits)
        outer_iter = outer_cv.split(X, y, groups)

    oof = np.full(len(y), np.nan)
    best_per_fold: list[tuple[int, float]] = []

    for fold_idx, (tr_o, te_o) in enumerate(outer_iter):
        X_tr, X_te = X.iloc[tr_o], X.iloc[te_o]
        X_tr, X_te = _impute_train_median(X_tr, X_te)
        y_tr, y_te = y.iloc[tr_o], y.iloc[te_o]
        g_tr = groups.iloc[tr_o] if groups is not None else None

        inner_cv = None
        if protocol == "random":
            inner_cv = KFold(n_splits=3, shuffle=True, random_state=rs + fold_idx)
        else:
            n_ig = g_tr.nunique()
            ispl = min(3, n_ig)
            if ispl >= 2:
                inner_cv = GroupKFold(n_splits=ispl)

        best_score = -np.inf
        best_md, best_lr = 6, 0.05

        if inner_cv is None:
            best_per_fold.append((best_md, best_lr))
            model = _make_hgb(best_md, best_lr, rs)
            model.fit(X_tr, y_tr)
            oof[te_o] = model.predict(X_te)
            continue

        for max_depth, lr in NESTED_PARAM_GRID:
            inner_scores: list[float] = []
            if protocol == "random":
                for tr_i, val_i in inner_cv.split(X_tr):
                    Xi_tr, Xi_val = X_tr.iloc[tr_i], X_tr.iloc[val_i]
                    yi_tr, yi_val = y_tr.iloc[tr_i], y_tr.iloc[val_i]
                    Xi_tr, Xi_val = _impute_train_median(Xi_tr, Xi_val)
                    m = _make_hgb(max_depth, lr, rs)
                    m.fit(Xi_tr, yi_tr)
                    pred = m.predict(Xi_val)
                    inner_scores.append(r2_score(yi_val, pred))
            else:
                for tr_i, val_i in inner_cv.split(X_tr, y_tr, g_tr):
                    Xi_tr, Xi_val = X_tr.iloc[tr_i], X_tr.iloc[val_i]
                    yi_tr, yi_val = y_tr.iloc[tr_i], y_tr.iloc[val_i]
                    Xi_tr, Xi_val = _impute_train_median(Xi_tr, Xi_val)
                    m = _make_hgb(max_depth, lr, rs)
                    m.fit(Xi_tr, yi_tr)
                    pred = m.predict(Xi_val)
                    inner_scores.append(r2_score(yi_val, pred))
            ms = float(np.mean(inner_scores))
            if ms > best_score:
                best_score = ms
                best_md, best_lr = max_depth, lr

        best_per_fold.append((best_md, best_lr))
        model = _make_hgb(best_md, best_lr, rs)
        model.fit(X_tr, y_tr)
        oof[te_o] = model.predict(X_te)

    return oof, best_per_fold


def bootstrap_delta_r2(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_reps: int,
    seed: int,
) -> tuple[np.ndarray, dict]:
    """
    Row-resampling bootstrap with replacement (same as common ML practice).
    Each replicate: resample rows -> drop singleton groups -> if n < N_SPLITS skip.
    Warning: duplicate specimen rows can leak in random K-fold; CI is indicative.
    """
    rng = np.random.default_rng(seed)
    n0 = len(y)
    deltas = []
    ok = 0
    for rep in range(n_reps):
        idx = rng.integers(0, n0, size=n0)
        Xb = X.iloc[idx].reset_index(drop=True)
        yb = y.iloc[idx].reset_index(drop=True)
        gb = groups.iloc[idx].reset_index(drop=True)
        vc = gb.value_counts()
        keep = vc[vc >= 2].index
        mask = gb.isin(keep)
        Xb, yb, gb = Xb.loc[mask], yb.loc[mask], gb.loc[mask]
        if len(yb) < N_SPLITS or gb.nunique() < 2:
            continue
        oof_r, _ = run_xgboost_oof(
            Xb, yb, None, "random", N_SPLITS, random_state=RANDOM_STATE, regressor_backend="hgb"
        )
        ng = min(N_SPLITS, gb.nunique())
        oof_g, _ = run_xgboost_oof(
            Xb, yb, gb, "group", ng, random_state=RANDOM_STATE, regressor_backend="hgb"
        )
        mr = compute_metrics(yb.values, oof_r)
        mg = compute_metrics(yb.values, oof_g)
        if not mr or not mg:
            continue
        dr2 = (mr.get("R2") or 0) - (mg.get("R2") or 0)
        deltas.append(dr2)
        ok += 1
    arr = np.array(deltas, dtype=float)
    summ = {
        "n_reps_requested": n_reps,
        "n_reps_valid": int(ok),
        "delta_R2_mean": float(np.mean(arr)) if len(arr) else None,
        "delta_R2_std": float(np.std(arr, ddof=1)) if len(arr) > 1 else None,
        "ci95_low": float(np.percentile(arr, 2.5)) if len(arr) else None,
        "ci95_high": float(np.percentile(arr, 97.5)) if len(arr) else None,
        "method": "row_bootstrap_with_replacement_HistGradientBoostingRegressor_hgb_default",
        "caveat": "Random K-fold on bootstrapped rows may place duplicate specimens in train and test; interpret CI as complementary to seed-sweep dispersion.",
        "tail_note": "Upper tail can exceed 1 when a bootstrap draw yields near-saturated random-fold R^2 alongside very negative grouped R^2; wide intervals reflect n=79 and resampling noise.",
    }
    return arr, summ


def shap_random_fold_aggregate(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series | None,
    feature_names: list[str],
    random_state: int,
) -> tuple[pd.DataFrame, object | None]:
    """Mean |SHAP| on held-out folds of Random 5-fold HistGBDT (no XGB)."""
    try:
        import shap  # noqa: WPS433
    except ImportError:
        return pd.DataFrame(), None

    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=random_state)
    all_abs = np.zeros(len(feature_names))
    total = 0
    for tr, te in cv.split(X):
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        X_tr, X_te = _impute_train_median(X_tr, X_te)
        y_tr = y.iloc[tr]
        model = _make_hgb(6, 0.05, random_state)
        model.fit(X_tr, y_tr)
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_te.values)
        all_abs += np.mean(np.abs(sv), axis=0) * len(te)
        total += len(te)
    mean_abs = all_abs / max(total, 1)
    df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False)
    return df, shap


def plot_shap_bar(df: pd.DataFrame, shap_module) -> None:
    if df.empty or shap_module is None:
        return
    FIG.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt

    apply_sci_figure_style()
    top = df.head(12)
    labels = [feature_name_to_label(str(x)) for x in top["feature"].values][::-1]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.barh(
        range(len(labels)),
        top["mean_abs_shap"].values[::-1],
        color="#3182bd",
        edgecolor="0.2",
        linewidth=0.35,
    )
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel(r"Mean $|\mathrm{SHAP}|$ (random 5-fold, HistGBDT; fold-weighted)")
    ax.set_title("Global SHAP magnitudes (exploratory)", fontsize=9)
    fig.tight_layout()
    save_fig_both(fig, FIG / "FigS2_SHAP_mean_abs_OOF")
    plt.close()


def plot_shap_beeswarm_median_imputed(
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: list[str],
    shap_module,
    out_stem: str = "optional_Fig_shap_beeswarm_medianImputed_notOOF",
) -> None:
    """Exploratory beeswarm: full-*n* median-imputed fit (not OOF). Excluded from default submission set."""
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    opt = FIG / "optional"
    opt.mkdir(parents=True, exist_ok=True)
    apply_sci_figure_style()
    name_labels = [feature_name_to_label(str(n)) for n in feature_names]
    Xf = X.copy()
    for c in Xf.columns:
        Xf[c] = Xf[c].fillna(float(np.nanmedian(Xf[c].astype(float))))
    model = _make_hgb(6, 0.05, 42)
    model.fit(Xf, y)
    explainer = shap_module.TreeExplainer(model)
    sv = explainer.shap_values(Xf.values)
    shap_module.summary_plot(
        sv, Xf, feature_names=name_labels, show=False, max_display=12, plot_size=(7.0, 5.0)
    )
    fig = plt.gcf()
    fig.suptitle(
        r"SHAP summary (full-$n$ fit; median imputation; not OOF) — exploratory",
        fontsize=8.5,
        y=1.01,
    )
    plt.tight_layout()
    save_fig_both(fig, opt / out_stem)
    plt.close()


def plot_calibration_bins(
    y: np.ndarray,
    pred_r: np.ndarray,
    pred_g: np.ndarray,
    n_bins: int = 8,
) -> None:
    """Simple calibration-style plot: deciles of predicted vs mean observed."""
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    apply_sci_figure_style()

    def curve(pred, ax, title, letter: str):
        m = np.isfinite(y) & np.isfinite(pred)
        yy, pp = y[m], pred[m]
        order = np.argsort(pp)
        edges = np.quantile(pp[order], np.linspace(0, 1, n_bins + 1))
        xmid, ymid = [], []
        for i in range(n_bins):
            sel = (pp >= edges[i]) & (pp <= edges[i + 1]) & (pp == pp)
            if np.sum(sel) < 2:
                continue
            xmid.append(np.mean(pp[sel]))
            ymid.append(np.mean(yy[sel]))
        ax.plot(
            xmid, ymid, "o-",
            color="#2171b5", ms=4, lw=1.0, label=r"Bin mean of $\mu$",
        )
        lim = max(np.nanmax(yy), np.nanmax(pp), 1e-6) * 1.05
        ax.plot([0, lim], [0, lim], "k--", alpha=0.55, lw=0.9, label="Identity")
        ax.set_xlabel(r"Bin mean of predicted $\hat{\mu}$")
        ax.set_ylabel(r"Bin mean of observed $\mu$")
        ax.set_title(title, pad=5)
        add_panel_letter(ax, letter)
        h, lab = ax.get_legend_handles_labels()
        if h:
            ax.legend(handles=h, labels=lab, loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)
        ax.set_aspect("equal", adjustable="box")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), layout="constrained")
    curve(
        pred_r,
        axes[0],
        "Random 5-fold OOF (quantile bins of $\\hat{\\mu}$)",
        "a",
    )
    curve(
        pred_g,
        axes[1],
        "Source-group 5-fold OOF (quantile bins of $\\hat{\\mu}$)",
        "b",
    )
    fig.suptitle(
        rf"Calibration check: mean observed vs mean predicted by bin ($n_{{\mathrm{{bins}}}}={n_bins}$)",
        fontsize=8.5,
        y=1.04,
    )
    save_fig_both(fig, FIG / "FigS3_calibration_bin_means")
    plt.close()


def merge_into_rc_delta_r2(payload: dict) -> None:
    p = RESULTS / "rc_delta_r2.json"
    if not p.is_file():
        print("Warning: rc_delta_r2.json missing; skipping merge.")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    prev = d.get("supplementary_diagnostics")
    if isinstance(prev, dict):
        prev.update(payload)
        d["supplementary_diagnostics"] = prev
    else:
        d["supplementary_diagnostics"] = payload
    p.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Merged supplementary_diagnostics into rc_delta_r2.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap-reps", type=int, default=1000)
    ap.add_argument("--skip-bootstrap", action="store_true")
    ap.add_argument("--skip-nested", action="store_true")
    ap.add_argument("--skip-shap", action="store_true")
    ap.add_argument("--skip-lasso", action="store_true")
    ap.add_argument("--skip-icc", action="store_true")
    ap.add_argument("--data", type=str, default=None)
    ap.add_argument(
        "--include-shap-beeswarm",
        action="store_true",
        help="Write non-OOF SHAP beeswarm to results/figures/optional/ (excluded from submission pack by default).",
    )
    args = ap.parse_args()

    data_path = Path(args.data) if args.data else DATA_CSV
    df, X, y, groups, use_cols = load_modeling_frame(data_path)
    RESULTS.mkdir(parents=True, exist_ok=True)

    out: dict = {}

    # --- ICC ---
    if not args.skip_icc:
        icc = compute_icc1_random_ratings(y.values, groups.values)
        out["icc_ductility_vs_source_group"] = icc
        with open(RESULTS / "icc_source_group_ductility.json", "w", encoding="utf-8") as f:
            json.dump(icc, f, indent=2)
        print("ICC(1):", icc.get("ICC1"), "  k=", icc.get("n_groups"))

    # --- LASSO ---
    if not args.skip_lasso:
        oof_lr = run_lasso_scaled_oof(X, y, None, "random", N_SPLITS, RANDOM_STATE)
        oof_lg = run_lasso_scaled_oof(X, y, groups, "group", min(N_SPLITS, groups.nunique()), RANDOM_STATE)
        mr, mg = compute_metrics(y.values, oof_lr), compute_metrics(y.values, oof_lg)
        row = [
            {**mr, "protocol": "RandomKFold", "model": "LassoCV_scaled"},
            {**mg, "protocol": "GroupKFold_source", "model": "LassoCV_scaled"},
        ]
        pd.DataFrame(row).to_csv(RESULTS / "rc_lasso_oof_performance.csv", index=False)
        out["lasso"] = {
            "R2_random": mr.get("R2"),
            "R2_group": mg.get("R2"),
            "delta_R2": (mr.get("R2") or 0) - (mg.get("R2") or 0),
        }
        print("Lasso delta_R2:", out["lasso"]["delta_R2"])

    # --- Nested CV (HistGBDT only) ---
    if not args.skip_nested:
        oof_nr, best_r = nested_cv_oof(X, y, groups, "random", N_SPLITS, RANDOM_STATE)
        oof_ng, best_g = nested_cv_oof(X, y, groups, "group", N_SPLITS, RANDOM_STATE)
        mnr, mng = compute_metrics(y.values, oof_nr), compute_metrics(y.values, oof_ng)
        nest = {
            "R2_random_nested": mnr.get("R2"),
            "R2_group_nested": mng.get("R2"),
            "delta_R2_nested": (mnr.get("R2") or 0) - (mng.get("R2") or 0),
            "nested_param_grid": [{"max_depth": a, "learning_rate": b} for a, b in NESTED_PARAM_GRID],
            "best_params_per_outer_fold_random": [{"max_depth": a, "learning_rate": b} for a, b in best_r],
            "best_params_per_outer_fold_group": [{"max_depth": a, "learning_rate": b} for a, b in best_g],
        }
        out["nested_cv_histgbdt"] = nest
        with open(RESULTS / "nested_cv_summary.json", "w", encoding="utf-8") as f:
            json.dump(nest, f, indent=2, ensure_ascii=False)
        print("Nested HistGBDT delta_R2:", nest["delta_R2_nested"])

    # --- Bootstrap ΔR² ---
    if not args.skip_bootstrap:
        print(f"Bootstrap delta_R2 ({args.bootstrap_reps} reps, may take a while)...")
        arr, bs_summ = bootstrap_delta_r2(X, y, groups, args.bootstrap_reps, seed=12345)
        np.savetxt(
            RESULTS / "bootstrap_delta_r2_samples.csv",
            arr.reshape(-1, 1),
            delimiter=",",
            header="delta_R2",
            comments="",
        )
        out["bootstrap_delta_R2"] = bs_summ
        with open(RESULTS / "bootstrap_delta_r2_summary.json", "w", encoding="utf-8") as f:
            json.dump(bs_summ, f, indent=2, ensure_ascii=False)
        print("Bootstrap CI 95%:", bs_summ.get("ci95_low"), bs_summ.get("ci95_high"))

    # --- SHAP ---
    if not args.skip_shap:
        sdf, shmod = shap_random_fold_aggregate(X, y, groups, use_cols, RANDOM_STATE)
        if not sdf.empty:
            sdf.to_csv(RESULTS / "shap_mean_abs_random_fold.csv", index=False)
            plot_shap_bar(sdf, shmod)
            try:
                if args.include_shap_beeswarm:
                    plot_shap_beeswarm_median_imputed(X, y, use_cols, shmod)
                    beeswarm_note = (
                        "results/figures/optional/optional_Fig_shap_beeswarm_medianImputed_notOOF.pdf — "
                        "exploratory; median-imputed full matrix, not OOF; not in main submission set."
                    )
                else:
                    beeswarm_note = "beeswarm not generated (pass --include-shap-beeswarm to write optional/ figure)"
            except Exception as e:
                beeswarm_note = f"beeswarm skipped: {e}"
            out["shap"] = {
                "top_features_by_mean_abs_shap": sdf.head(8).to_dict(orient="records"),
                "csv": "results/shap_mean_abs_random_fold.csv",
                "beeswarm_median_imputed_note": beeswarm_note,
            }
            print("SHAP table written.")
        else:
            out["shap"] = {"note": "shap package not installed or failed"}
            print("SHAP skipped (install `shap` for TreeExplainer plots).")

    # --- Calibration plot from main OOF ---
    oof_path = RESULTS / "rc_oof_predictions.csv"
    if oof_path.is_file():
        oo = pd.read_csv(oof_path)
        if "oof_random" in oo.columns and "oof_group" in oo.columns and "ductility_estimate" in oo.columns:
            yv = oo["ductility_estimate"].values
            plot_calibration_bins(yv, oo["oof_random"].values, oo["oof_group"].values)
            out["calibration_bins_figure"] = "results/figures/FigS3_calibration_bin_means.pdf"
            print("Calibration figures saved.")

    merge_into_rc_delta_r2(out)
    print("Done. Outputs under", RESULTS)


if __name__ == "__main__":
    main()
