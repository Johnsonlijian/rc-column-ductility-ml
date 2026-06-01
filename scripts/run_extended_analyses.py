"""
Paper 4 — Extended benchmarks (seeds, LOGO, Ridge, permutation importance, yield-ratio sensitivity).

Run from Paper04 root:  python scripts/run_extended_analyses.py

Requires: data/processed/rc_ml_dataset.csv (run merge_rc_for_ml.py after extract).
Sensitivity mode re-runs extract+merge for alternate yield ratios (slow).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

# Import from sibling module
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_rc_ml_analysis import (  # noqa: E402
    N_SPLITS,
    RANDOM_STATE,
    ROOT as PAPER_ROOT,
    _impute_train_median,
    _make_regressor,
    compute_metrics,
    load_modeling_frame,
    run_xgboost_oof,
)

RESULTS = PAPER_ROOT / "results"
SEEDS = list(range(1000, 1050))  # 50 seeds for random K-fold stability


def run_ridge_oof(X, y, groups, cv_type: str, n_splits: int, random_state: int = 42, alpha: float = 10.0):
    from sklearn.model_selection import GroupKFold, KFold

    if cv_type == "random":
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        split_iter = cv.split(X)
    else:
        n_g = groups.nunique()
        splits = min(n_splits, n_g)
        if splits < 2:
            raise ValueError("Not enough groups")
        cv = GroupKFold(n_splits=splits)
        split_iter = cv.split(X, y, groups)

    oof = np.full(len(y), np.nan)
    fold_rows = []
    for fold_idx, (tr, te) in enumerate(split_iter):
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        X_tr, X_te = _impute_train_median(X_tr, X_te)
        y_tr, y_te = y.iloc[tr], y.iloc[te]
        model = Ridge(alpha=alpha)
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        oof[te] = pred
        m = compute_metrics(y_te.values, pred)
        m["fold"] = fold_idx
        m["n_test"] = len(te)
        if groups is not None:
            m["test_groups"] = sorted(groups.iloc[te].unique().tolist())
        fold_rows.append(m)
    return oof, fold_rows


def run_logo_gbdt(X, y, groups, random_state: int = 42, regressor_backend: str = "hgb"):
    """Leave-one-group-out OOF with the same regressor as main CV (default HistGBDT)."""
    logo = LeaveOneGroupOut()
    oof = np.full(len(y), np.nan)
    fold_rows = []
    for fold_idx, (tr, te) in enumerate(logo.split(X, y, groups)):
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        X_tr, X_te = _impute_train_median(X_tr, X_te)
        y_tr, y_te = y.iloc[tr], y.iloc[te]
        model = _make_regressor(random_state, backend=regressor_backend)
        if model.__class__.__name__ == "XGBRegressor":
            model.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)
        else:
            model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        oof[te] = pred
        m = compute_metrics(y_te.values, pred)
        m["fold"] = fold_idx
        m["n_test"] = len(te)
        m["held_out_group"] = groups.iloc[te].iloc[0] if len(te) else ""
        fold_rows.append(m)
    return oof, fold_rows


def permutation_importance_grouped_cv(
    X, y, groups, n_splits: int = 5, n_repeats: int = 15, random_state: int = 42, regressor_backend: str = "hgb"
):
    """Average permutation importance across GroupKFold folds (test sets).

    Returns mean importance per feature (across folds) and the mean across folds of sklearn's
    `importances_std` (within-fold std across repeats) — useful as an uncertainty indicator
    at modest *n*.
    """
    cv = GroupKFold(n_splits=min(n_splits, groups.nunique()))
    means = []
    stds = []
    for tr, te in cv.split(X, y, groups):
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        X_tr, X_te = _impute_train_median(X_tr, X_te)
        y_tr, y_te = y.iloc[tr], y.iloc[te]
        model = _make_regressor(random_state, backend=regressor_backend)
        model.fit(X_tr, y_tr)
        r = permutation_importance(
            model,
            X_te,
            y_te,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=-1,
        )
        means.append(r.importances_mean)
        stds.append(r.importances_std)
    arr_m = np.vstack(means)
    arr_s = np.vstack(stds)
    return np.mean(arr_m, axis=0), np.mean(arr_s, axis=0), list(X.columns)


def permutation_test_shuffled_source_labels(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    observed_delta: float,
    n_perm: int,
    random_state: int,
    reg_be: str,
) -> dict:
    """
    Empirical p-value: under random reassignments of the multiset of `source_group` labels
    across rows, how often is (R2_random - R2_pseudo_group) >= observed headline delta?
    Same HistGBDT protocol as the main run.
    """
    rng = np.random.default_rng(random_state)
    g0 = groups.to_numpy()
    d_list: list[float] = []
    n_ge = 0
    for _ in range(n_perm):
        g_perm = g0.copy()
        rng.shuffle(g_perm)
        g_s = pd.Series(g_perm, index=groups.index)
        oof_r, _ = run_xgboost_oof(
            X, y, None, "random", N_SPLITS, random_state=RANDOM_STATE, regressor_backend=reg_be
        )
        ng = min(N_SPLITS, g_s.nunique())
        oof_g, _ = run_xgboost_oof(
            X, y, g_s, "group", ng, random_state=RANDOM_STATE, regressor_backend=reg_be
        )
        mr, mg = compute_metrics(y.values, oof_r), compute_metrics(y.values, oof_g)
        d = (mr.get("R2") or 0) - (mg.get("R2") or 0)
        d_list.append(d)
        if d >= float(observed_delta) - 1e-12:
            n_ge += 1
    arr = np.array(d_list, dtype=float) if d_list else np.array([], dtype=float)
    p_emp = (1 + n_ge) / (1 + n_perm) if n_perm else float("nan")
    return {
        "n_perm": n_perm,
        "observed_delta_R2": float(observed_delta),
        "n_perm_d_ge_observed": int(n_ge),
        "p_value_empirical_one_sided_d_ge_observed": float(p_emp),
        "delta_R2_mean_under_shuffle": float(np.mean(arr)) if len(arr) else None,
        "delta_R2_std_under_shuffle": float(np.std(arr, ddof=0)) if len(arr) > 1 else None,
        "method": "shuffle_source_group_label_multiset_preserve_n_groups_HistGBDT",
    }


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--only-sensitivity", action="store_true", help="Only run yield-ratio extract/merge/CV (skip seeds/Ridge/LOGO/perm).")
    ap.add_argument(
        "--skip-yield-sensitivity",
        action="store_true",
        help="Skip slow yield-ratio chain (use after sensitivity already run).",
    )
    ap.add_argument(
        "--regressor",
        choices=("hgb", "xgb"),
        default="hgb",
        help="Must match run_rc_ml_analysis.py; default hgb = HistGradientBoostingRegressor (manuscript).",
    )
    ap.add_argument(
        "--permutation-test-reps",
        type=int,
        default=300,
        help="Permutation test: shuffle source_group labels, recompute random-vs-pseudo-group delta R2 (default 300).",
    )
    ap.add_argument(
        "--skip-permutation-test",
        action="store_true",
        help="Skip shuffled source_group label null (saves time).",
    )
    args = ap.parse_args()
    reg_be = args.regressor

    RESULTS.mkdir(parents=True, exist_ok=True)

    if args.only_sensitivity:
        _run_yield_sensitivity_only(reg_be)
        _merge_into_rc_delta_r2(update_sensitivity=True)
        return

    df, X, y, groups, use_cols = load_modeling_frame(PAPER_ROOT / "data" / "processed" / "rc_ml_dataset.csv")
    n_g = groups.nunique()

    # --- 1) Fixed GroupKFold R² at default seed (reference for ΔR² seed sweep)
    oof_g_ref, _ = run_xgboost_oof(
        X, y, groups, "group", N_SPLITS, random_state=RANDOM_STATE, regressor_backend=reg_be
    )
    r2_group_ref = compute_metrics(y.values, oof_g_ref).get("R2", np.nan)

    # --- 2) Seed sweep: Random K-fold only
    rows = []
    for seed in SEEDS:
        oof_r, _ = run_xgboost_oof(
            X, y, None, "random", N_SPLITS, random_state=seed, regressor_backend=reg_be
        )
        m = compute_metrics(y.values, oof_r)
        rows.append(
            {
                "seed": seed,
                "R2_random_GBDT": m.get("R2"),
                "RMSE_random": m.get("RMSE"),
                "delta_R2_vs_group5": (m.get("R2") or 0) - (r2_group_ref or 0),
            }
        )
    df_seeds = pd.DataFrame(rows)
    df_seeds.to_csv(RESULTS / "seed_sweep_random_kfold.csv", index=False)
    summ = {
        "n_seeds": len(SEEDS),
        "R2_random_mean": float(df_seeds["R2_random_GBDT"].mean()),
        "R2_random_std": float(df_seeds["R2_random_GBDT"].std()),
        "delta_R2_mean": float(df_seeds["delta_R2_vs_group5"].mean()),
        "delta_R2_std": float(df_seeds["delta_R2_vs_group5"].std()),
        "R2_group5_fixed_reference": float(r2_group_ref),
    }
    with open(RESULTS / "seed_sweep_random_kfold_summary.json", "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=2, ensure_ascii=False)

    # --- 3) Ridge regression (same 5-fold protocols)
    oof_rr, folds_rr = run_ridge_oof(X, y, None, "random", N_SPLITS, random_state=RANDOM_STATE)
    oof_rg, folds_rg = run_ridge_oof(X, y, groups, "group", min(N_SPLITS, n_g), random_state=RANDOM_STATE)
    met_rr = compute_metrics(y.values, oof_rr)
    met_rr["model"] = "Ridge"
    met_rr["protocol"] = "RandomKFold"
    met_rg = compute_metrics(y.values, oof_rg)
    met_rg["model"] = "Ridge"
    met_rg["protocol"] = "GroupKFold_source"
    pd.DataFrame([met_rr, met_rg]).to_csv(RESULTS / "rc_ridge_oof_performance.csv", index=False)

    # --- 4) Leave-one-group-out (HistGBDT / XGB)
    oof_logo, folds_logo = run_logo_gbdt(
        X, y, groups, random_state=RANDOM_STATE, regressor_backend=reg_be
    )
    met_logo = compute_metrics(y.values, oof_logo)
    met_logo["protocol"] = "LeaveOneGroupOut_GBDT"
    pd.DataFrame(folds_logo).to_csv(RESULTS / "rc_logo_fold_metrics.csv", index=False)
    pd.DataFrame([met_logo]).to_csv(RESULTS / "rc_logo_oof_performance.csv", index=False)

    # --- 5) Permutation importance
    imp_mean, imp_std, names = permutation_importance_grouped_cv(
        X, y, groups, n_splits=5, n_repeats=15, regressor_backend=reg_be
    )
    pd.DataFrame(
        {"feature": names, "importance_mean": imp_mean, "importance_std_repeats_avg_across_folds": imp_std}
    ).sort_values("importance_mean", ascending=False).to_csv(RESULTS / "permutation_importance_groupcv_mean.csv", index=False)

    # Merge summaries for one JSON
    extended = {
        "seed_sweep_random_kfold": summ,
        "ridge_R2_random": met_rr.get("R2"),
        "ridge_R2_group": met_rg.get("R2"),
        "ridge_delta_R2": (met_rr.get("R2") or 0) - (met_rg.get("R2") or 0),
        "logo_R2_GBDT": met_logo.get("R2"),
        "logo_RMSE": met_logo.get("RMSE"),
        "top_perm_importance": [
            {"feature": names[i], "importance_mean": float(imp_mean[i])}
            for i in np.argsort(-imp_mean)[:8]
        ],
    }
    with open(RESULTS / "extended_analyses_summary.json", "w", encoding="utf-8") as f:
        json.dump(extended, f, indent=2, ensure_ascii=False)

    if not args.skip_permutation_test:
        lpj = RESULTS / "rc_delta_r2.json"
        if lpj.is_file():
            with open(lpj, encoding="utf-8") as f:
                base = json.load(f)
            obs_d = float(base.get("delta_R2", 0.0))
            print(
                f"\n=== Permutation null: shuffle source_group labels ({args.permutation_test_reps} reps) ==="
            )
            pt = permutation_test_shuffled_source_labels(
                X,
                y,
                groups,
                observed_delta=obs_d,
                n_perm=int(args.permutation_test_reps),
                random_state=42,
                reg_be=reg_be,
            )
            extended["permutation_test_shuffled_source_labels"] = pt
            with open(RESULTS / "extended_analyses_summary.json", "w", encoding="utf-8") as f:
                json.dump(extended, f, indent=2, ensure_ascii=False)
            p_out = RESULTS / "permutation_test_shuffled_source_labels.json"
            with open(p_out, "w", encoding="utf-8") as f:
                json.dump(pt, f, indent=2, ensure_ascii=False)
            print("  p (empirical, one-sided):", pt.get("p_value_empirical_one_sided_d_ge_observed"), p_out)
        else:
            print("Warning: rc_delta_r2.json missing; skipping permutation test.")

    print("=== Extended analyses done ===")
    print(json.dumps(summ, indent=2))
    print("Ridge R2 random / group:", met_rr.get("R2"), met_rg.get("R2"))
    print("LOGO R2:", met_logo.get("R2"))

    if not args.skip_yield_sensitivity:
        # --- 6) Yield-ratio sensitivity (subprocess: extract -> merge -> in-process metrics only)
        print("\n=== Yield-ratio sensitivity (may take several minutes) ===")
        _run_yield_sensitivity_only(reg_be)
    else:
        print("\nSkipped yield-ratio sensitivity (--skip-yield-sensitivity).")

    _merge_into_rc_delta_r2(update_sensitivity=not args.skip_yield_sensitivity)

    print(f"\nAll outputs under {RESULTS}")


def _merge_into_rc_delta_r2(update_sensitivity: bool) -> None:
    """Overlay `extended_analyses` (and optionally `sensitivity_yield_ratio`) onto `rc_delta_r2.json`.

    Requires a prior run of `run_rc_ml_analysis.py` for the base lock file.
    """
    lp = RESULTS / "rc_delta_r2.json"
    if not lp.is_file():
        print("Warning: rc_delta_r2.json missing — run run_rc_ml_analysis.py first; skipping merge.")
        return
    with open(lp, encoding="utf-8") as f:
        d = json.load(f)
    es = RESULTS / "extended_analyses_summary.json"
    if es.is_file():
        with open(es, encoding="utf-8") as f:
            d["extended_analyses"] = json.load(f)
    abl = RESULTS / "ablation_no_P_over_D.json"
    if abl.is_file():
        with open(abl, encoding="utf-8") as f:
            d["ablation_no_P_over_D"] = json.load(f)
    sens = RESULTS / "sensitivity_yield_ratio.json"
    if update_sensitivity and sens.is_file():
        with open(sens, encoding="utf-8") as f:
            d["sensitivity_yield_ratio"] = json.load(f)
    with open(lp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2, ensure_ascii=False)


def _run_yield_sensitivity_only(reg_be: str = "hgb"):
    """Re-run extract/merge/CV for alternate yield ratios only."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    yratios = [0.6, 0.7, 0.8]
    sens = []
    for yr in yratios:
        tag = f"{int(round(yr * 100)):d}"
        feat_out = PAPER_ROOT / "data" / "features" / f"rc_hysteresis_features_yield{tag}.csv"
        data_out = PAPER_ROOT / "data" / "processed" / f"rc_ml_dataset_yield{tag}.csv"
        subprocess.run(
            [
                sys.executable,
                str(PAPER_ROOT / "scripts" / "extract_peer_spd.py"),
                "--yield-ratio",
                str(yr),
                "--out",
                str(feat_out),
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                str(PAPER_ROOT / "scripts" / "merge_rc_for_ml.py"),
                "--features",
                str(feat_out),
                "--out",
                str(data_out),
            ],
            check=True,
        )
        dfi, Xi, yi, gi, _uci = load_modeling_frame(data_out)
        if len(yi) < N_SPLITS:
            sens.append({"yield_ratio": yr, "error": "too_few_samples_after_filter"})
            continue
        oof_r, _ = run_xgboost_oof(
            Xi, yi, None, "random", N_SPLITS, random_state=RANDOM_STATE, regressor_backend=reg_be
        )
        oof_g, _ = run_xgboost_oof(
            Xi, yi, gi, "group", min(N_SPLITS, gi.nunique()), random_state=RANDOM_STATE, regressor_backend=reg_be
        )
        mr, mg = compute_metrics(yi.values, oof_r), compute_metrics(yi.values, oof_g)
        sens.append(
            {
                "yield_ratio": yr,
                "n": len(yi),
                "n_groups": int(gi.nunique()),
                "R2_random": mr.get("R2"),
                "R2_group": mg.get("R2"),
                "delta_R2": (mr.get("R2") or 0) - (mg.get("R2") or 0),
            }
        )
    with open(RESULTS / "sensitivity_yield_ratio.json", "w", encoding="utf-8") as f:
        json.dump(sens, f, indent=2, ensure_ascii=False)
    pd.DataFrame(sens).to_csv(RESULTS / "sensitivity_yield_ratio.csv", index=False)
    print("Yield sensitivity:", sens)


if __name__ == "__main__":
    main()
