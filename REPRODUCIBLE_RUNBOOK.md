# Reproducible Runbook

## Scope

This runbook reproduces the source-aware RC-column ductility analyses and generated figures from the derived model-ready dataset. Raw PEER Structural Performance Database files are not redistributed.

## Environment

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On Windows:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Primary analysis order

Run from the repository root:

```bash
python scripts/run_r02_method_hardening.py
python scripts/run_r03_campaign_structure_audit.py
python scripts/run_r03_empirical_formula_audit.py
python scripts/run_r04_reference_audit.py
python scripts/run_r04_formula_domain_audit.py
python scripts/run_r04_realdata_figures.py
python scripts/run_r05_source_domain_transfer.py
python scripts/run_r08_eesd_transfer_risk_increment.py
python scripts/run_r09_domain_aware_baselines.py
```

## Key outputs

- R05 LOGO transfer: `results/r05_logo_global_metrics.csv`, `results/r05_logo_campaign_transfer_map.csv`
- R05 source-count curve: `results/r05_source_count_learning_curve_summary.csv`
- R08 mechanical-domain distance: `results/r08_mechanical_domain_distance.csv`
- R08 regime-proxy summary: `results/r08_regime_proxy_transfer_summary.csv`
- R08 coverage-aware source selection: `results/r08_coverage_source_selection_summary.csv`
- R08 figures: `figures/R08_*`
- R09 campaign-balanced baseline: `results/r09_domain_balanced_global_metrics.csv`

## Evidence boundaries

- The primary manuscript evidence uses 79 specimens and 16 experimental campaigns.
- Four single-specimen processed source groups are recorded as candidate extensions only in `results/r08_candidate_extension_pool_audit.csv`.
- Empirical-formula outputs are supplementary stress tests until calibration-domain and input-definition matching is completed.
- Generated scientific figures are produced from real project data and scripts; AI-generated images are not used as scientific evidence.
