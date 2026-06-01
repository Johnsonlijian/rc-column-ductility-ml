"""
Physics-constrained ML for RC column displacement ductility.
Encodes six physical mechanisms as features and benchmarks against empirical formulas.
"""
import json, os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "processed" / "rc_ml_dataset.csv"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
N_SPLITS = 5


def load_data():
    df = pd.read_csv(DATA_CSV)
    # Keep only rows with valid ductility
    y_raw = df['ductility_estimate'].astype(float)
    valid = y_raw.notna() & (y_raw > 0) & np.isfinite(y_raw)
    df = df[valid].copy()
    # Remove singleton groups
    vc = df['source_group'].value_counts()
    valid_groups = vc[vc >= 2].index
    df = df[df['source_group'].isin(valid_groups)].copy()
    # Also filter section_type if only one
    st_vc = df['section_type'].value_counts()
    if 'Rectangular' in st_vc.index and st_vc.get('Circular', 0) < 2:
        pass  # keep all for now
    print(f'Loaded: {len(df)} specimens, {df["source_group"].nunique()} groups')
    return df


def compute_features(df):
    df = df.copy()
    B = df['B_mm'].values.astype(float)
    H = df['H_mm'].values.astype(float)
    L = df['L_mm'].values.astype(float)
    fc = df['fc_MPa'].values.astype(float)
    fy = df['fy_long_MPa'].values.astype(float)
    rho_l = df['rho_long'].values.astype(float)
    rho_t = df['rho_trans'].values.astype(float)
    P = df['axial_load_kN'].values.astype(float)
    D_eq = df['D_eq_mm'].values.astype(float)

    Ag = np.maximum(B * H, 100)  # avoid zero area
    fc_Mpa = np.maximum(fc, 5)

    # 1. Axial load ratio (properly normalized: P/(Ag*f'c))
    n = np.clip(P * 1000 / (Ag * fc_Mpa), 0, 1.5)
    df['phys_axial_ratio'] = n

    # 2. Shear span ratio
    df['phys_shear_span'] = L / np.maximum(H, 50)

    # 3. Confinement index (simplified Mander: rho_t * fyt / f'c)
    rho_t_safe = np.maximum(rho_t, 0.0001)
    conf_idx = rho_t_safe * 400 / fc_Mpa
    df['phys_confinement'] = conf_idx

    # 4. Longitudinal mechanical reinforcement ratio (omega = rho*fy/f'c)
    df['phys_omega_l'] = rho_l * fy / fc_Mpa

    # 5. Shear demand proxy (aspect * axial)
    df['phys_shear_demand'] = (L / np.maximum(D_eq, 50)) * np.maximum(n, 0.01)

    # 6. Size effect factor (Bazant: 1/sqrt(1+D/D0))
    D0 = 300
    df['phys_size_factor'] = 1.0 / np.sqrt(1.0 + D_eq / D0)

    # 7. Interaction: axial * confinement
    df['phys_n_conf'] = n * conf_idx

    # 8. Flexure index (tension control: omega / axial)
    df['phys_flexure'] = df['phys_omega_l'] / np.maximum(n + 0.05, 0.1)

    return df


def empirical_panagiotakos_fardis(df):
    L = df['L_mm'].values.astype(float)
    H = df['H_mm'].values.astype(float)
    fc = np.maximum(df['fc_MPa'].values.astype(float), 5)
    fy = df['fy_long_MPa'].values.astype(float)
    rho_t = df['rho_trans'].values.astype(float)
    P = df['axial_load_kN'].values.astype(float)
    Ag = df['B_mm'].values.astype(float) * H
    n = np.clip(P * 1000 / (Ag * fc), 0, 0.6)
    Es = 200000

    eps_y = fy / Es
    c_y = H * (0.25 + 0.15 * n)
    phi_y = eps_y / np.maximum(H - c_y, 50)

    eps_cu = np.clip(0.0035 + 0.1 * rho_t * 400 / fc, 0.003, 0.03)
    c_u = H * (0.1 + 0.2 * n) / np.maximum(1 + 3 * rho_t, 1)
    phi_u = eps_cu / np.maximum(c_u, 20)

    Lp = np.clip(0.08 * L + 0.022 * fy * 25 / fc, H * 0.5, L * 0.5)
    Delta_y = phi_y * L * L / 3
    Delta_p = (phi_u - phi_y) * Lp * (L - 0.5 * Lp)
    mu = (Delta_y + Delta_p) / np.maximum(Delta_y, 1e-10)
    return np.maximum(mu, 1.0)


def empirical_elwood_moehle(df):
    L = df['L_mm'].values.astype(float)
    H = df['H_mm'].values.astype(float)
    fc = np.maximum(df['fc_MPa'].values.astype(float), 5)
    rho_t = df['rho_trans'].values.astype(float)
    P = df['axial_load_kN'].values.astype(float)
    Ag = df['B_mm'].values.astype(float) * H
    n = np.clip(P * 1000 / (Ag * fc), 0, 0.6)
    drift_pct = np.clip(4.0 - 2.0 * n - 3.0 * np.maximum(0.004 - rho_t, 0), 0.5, 8.0)
    drift_rad = drift_pct / 100
    mu = drift_rad * L / np.maximum(H * 0.005, 1e-10)
    return np.maximum(mu, 1.0)


def empirical_haselton(df):
    L = df['L_mm'].values.astype(float)
    H = df['H_mm'].values.astype(float)
    fc = np.maximum(df['fc_MPa'].values.astype(float), 5)
    rho_t = df['rho_trans'].values.astype(float)
    P = df['axial_load_kN'].values.astype(float)
    Ag = df['B_mm'].values.astype(float) * H
    n = P * 1000 / (Ag * fc)
    theta_p = np.clip(0.12 - 0.05 * n + 0.5 * rho_t, 0.005, 0.15)
    mu = 1 + theta_p * (L / H) / 0.005
    return np.maximum(mu, 1.0)


def aci318_ductility(df):
    rho_t = df['rho_trans'].values.astype(float)
    fc = np.maximum(df['fc_MPa'].values.astype(float), 5)
    P = df['axial_load_kN'].values.astype(float)
    Ag = df['B_mm'].values.astype(float) * df['H_mm'].values.astype(float)
    n = P * 1000 / (Ag * fc)
    phi_f = np.where(n < 0.1, 0.9, np.where(n < 0.4, 0.75, 0.65))
    conf_boost = 1 + 2 * np.minimum(rho_t, 0.02) / 0.01
    mu = 1.5 * phi_f * conf_boost / np.maximum(0.65, n + 0.1)
    return np.maximum(mu, 1.0)


def oof_eval(X, y, groups, protocol, model=None, scale=True):
    if scale:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X.values

    if model is None:
        model = HistGradientBoostingRegressor(
            max_depth=6, learning_rate=0.05, max_iter=400,
            l2_regularization=1.0, random_state=RANDOM_STATE)

    if protocol == 'random':
        cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        grp = None
    else:
        cv = GroupKFold(n_splits=N_SPLITS)
        grp = groups

    y_pred = np.full(len(y), np.nan)
    for tr_idx, te_idx in cv.split(X_scaled, y, grp):
        X_tr = X_scaled[tr_idx]
        y_tr = y[tr_idx]
        X_te = X_scaled[te_idx]
        model.fit(X_tr, y_tr)
        y_pred[te_idx] = model.predict(X_te)

    mask = np.isfinite(y) & np.isfinite(y_pred) & (y > 0)
    if mask.sum() < 5:
        return {'R2': float('nan'), 'RMSE': float('nan'), 'MAE': float('nan'),
                'ratio': float('nan'), 'n_valid': int(mask.sum())}
    r2 = r2_score(y[mask], y_pred[mask])
    rmse = np.sqrt(mean_squared_error(y[mask], y_pred[mask]))
    mae = mean_absolute_error(y[mask], y_pred[mask])
    ratio = np.mean(y_pred[mask] / y[mask])
    return {'R2': float(r2), 'RMSE': float(rmse), 'MAE': float(mae),
            'ratio': float(ratio), 'n_valid': int(mask.sum()), 'y_pred': y_pred}


def dummy_baseline(y, groups, protocol):
    if protocol == 'random':
        cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        grp = None
    else:
        cv = GroupKFold(n_splits=N_SPLITS)
        grp = groups

    y_pred = np.full(len(y), np.nan)
    for tr_idx, te_idx in cv.split(np.zeros((len(y), 1)), y, grp):
        y_pred[te_idx] = np.mean(y[tr_idx])

    mask = np.isfinite(y) & np.isfinite(y_pred) & (y > 0)
    if mask.sum() < 5:
        return float('nan')
    return float(r2_score(y[mask], y_pred[mask]))


def main():
    print('=' * 60)
    print('Physics-Constrained ML for RC Column Ductility')
    print('=' * 60)

    df = load_data()
    df = compute_features(df)

    y = df['ductility_estimate'].values.astype(float)
    groups = df['source_group'].values

    base_cols = ['B_mm', 'H_mm', 'L_mm', 'D_eq_mm', 'fc_MPa', 'fy_long_MPa',
                 'rho_long', 'rho_trans', 'axial_load_kN', 'P_over_D',
                 'L_over_h', 'aspect_BH']
    phys_cols = ['phys_axial_ratio', 'phys_shear_span', 'phys_confinement',
                 'phys_omega_l', 'phys_shear_demand', 'phys_size_factor',
                 'phys_n_conf', 'phys_flexure']
    aug_cols = base_cols + phys_cols

    results = {}

    # 1. Pure ML baseline
    print('\n--- 1. Pure ML (12 base features) ---')
    Xb = df[base_cols].fillna(df[base_cols].median())
    r1 = oof_eval(Xb, y, groups, 'random')
    g1 = oof_eval(Xb, y, groups, 'grouped')
    dg1 = dummy_baseline(y, groups, 'grouped')
    dr2 = r1['R2'] - g1['R2']
    print(f'  Random R2={r1["R2"]:.4f}  Grouped R2={g1["R2"]:.4f}  '
          f'Dummy_grouped={dg1:.4f}  DeltaR2={dr2:.4f}  n={r1["n_valid"]}')
    results['baseline'] = {'random_R2': r1['R2'], 'grouped_R2': g1['R2'],
                           'dummy_grouped': dg1, 'delta_R2': dr2}

    # 2. Physics augmented
    print('\n--- 2. Physics-Augmented (20 features) ---')
    Xa = df[aug_cols].fillna(df[aug_cols].median())
    r2 = oof_eval(Xa, y, groups, 'random')
    g2 = oof_eval(Xa, y, groups, 'grouped')
    dr2a = r2['R2'] - g2['R2']
    imp = g2['R2'] - g1['R2']
    print(f'  Random R2={r2["R2"]:.4f}  Grouped R2={g2["R2"]:.4f}  '
          f'DeltaR2={dr2a:.4f}  Improvement={imp:+.4f}')
    results['physics_augmented'] = {'random_R2': r2['R2'],
        'grouped_R2': g2['R2'], 'delta_R2': dr2a, 'improvement': imp}

    # 3. Physics only
    print('\n--- 3. Physics-Only (8 derived features) ---')
    Xp = df[phys_cols].fillna(df[phys_cols].median())
    r3 = oof_eval(Xp, y, groups, 'random')
    g3 = oof_eval(Xp, y, groups, 'grouped')
    dr2p = r3['R2'] - g3['R2']
    print(f'  Random R2={r3["R2"]:.4f}  Grouped R2={g3["R2"]:.4f}  '
          f'DeltaR2={dr2p:.4f}')
    results['physics_only'] = {'random_R2': r3['R2'],
        'grouped_R2': g3['R2'], 'delta_R2': dr2p}

    # 4. Empirical formulas
    print('\n--- 4. Empirical Formula Benchmarks ---')
    masks = np.isfinite(y) & (y > 0)
    formulas = {
        'Panagiotakos-Fardis (2001)': empirical_panagiotakos_fardis(df),
        'Elwood-Moehle (2005)': empirical_elwood_moehle(df),
        'Haselton CP (2008)': empirical_haselton(df),
        'ACI 318 simplified': aci318_ductility(df),
    }
    emp = {}
    for nm, mu_p in formulas.items():
        pm = masks & np.isfinite(mu_p) & (mu_p > 0) & (mu_p < 50)
        if pm.sum() > 5:
            r2e = r2_score(y[pm], mu_p[pm])
            rmse_e = np.sqrt(mean_squared_error(y[pm], mu_p[pm]))
            ratio_e = np.mean(mu_p[pm] / y[pm])
            print(f'  {nm}: R2={r2e:.4f}  RMSE={rmse_e:.3f}  '
                  f'pred/true={ratio_e:.3f}')
            emp[nm] = {'R2': r2e, 'RMSE': rmse_e, 'ratio': ratio_e}
    results['empirical'] = emp

    # 5. Ridge/LASSO with physics
    print('\n--- 5. Linear with Physics ---')
    for name, model in [('Ridge', Ridge(alpha=10)),
                         ('LASSO', Lasso(alpha=1.0, max_iter=5000))]:
        rr = oof_eval(Xa, y, groups, 'random', model=model)
        gg = oof_eval(Xa, y, groups, 'grouped', model=model)
        print(f'  {name}: Random R2={rr["R2"]:.4f}  '
              f'Grouped R2={gg["R2"]:.4f}')
        results[f'{name.lower()}_physics'] = {
            'random_R2': rr['R2'], 'grouped_R2': gg['R2']}

    # Summary
    print('\n' + '=' * 60)
    print('CRITICAL METRICS')
    print('=' * 60)
    print(f'  Baseline grouped R2:        {g1["R2"]:.4f}')
    print(f'  Physics-aug grouped R2:     {g2["R2"]:.4f}')
    print(f'  Physics improvement:         {imp:+.4f}')
    print(f'  Dummy grouped baseline:      {dg1:.4f}')
    print(f'  ML vs Dummy margin (group):  {g2["R2"]-dg1:+.4f}')
    if emp:
        best_emp = max(emp.items(), key=lambda x: x[1]['R2'])
        print(f'  Best empirical: {best_emp[0]}  R2={best_emp[1]["R2"]:.4f}')
        print(f'  ML vs empirical margin:      '
              f'{g2["R2"]-best_emp[1]["R2"]:+.4f}')

    out_path = OUT_DIR / 'physics_constrained_results.json'
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, default=float)
    print(f'\nSaved: {out_path}')

    return results


if __name__ == '__main__':
    main()
