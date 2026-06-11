# Reproducible Runbook

## Scope

This runbook reproduces the source-aware RC-column displacement-ductility analyses and generated figures from derived project data. Raw PEER Structural Performance Database files are not redistributed.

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

## External Files

The primary processed dataset is included in the repository. Some provenance audits require official PEER/NISEE property tables:

- `rectangular_properties.txt`
- `spiral_properties.txt`

Place these files under `data/external/peer_spd_official/` before rerunning official-property matching from raw PEER/NISEE sources. These raw third-party files are not included in the public repository.

The XML metadata script can fetch PEER/NISEE XML detail records from the official display endpoint when local XML files are absent. Raw XML detail files are not redistributed; derived label tables are included.

## Recommended Analysis Order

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
python scripts/run_r10_r40_r41_official_expansion_failure_labels.py
python scripts/run_r11_peer_xml_damage_protocol_labels.py
python scripts/run_r12_r15_mechanism_observability_diagnostics.py
python scripts/run_r17_eesd_hard_increment.py
python scripts/run_r18_eesd_structure_evidence_compression.py
python scripts/create_r20_fig7_evidence_bound_expansion.py
python scripts/run_r30_verified_public_campaign_expansion.py
python scripts/run_r31_submission_ready_expansion_figure.py
python scripts/run_r42_acceptance_rescue.py
python scripts/run_r42_rescue_figures.py
```

The script names retain historical analysis identifiers for reproducibility. They should be interpreted as analysis modules.

## Key Output Families

| Output family | Main files |
|---|---|
| Primary source-domain transfer | `results/r05_logo_global_metrics.csv`, `results/r05_logo_campaign_transfer_map.csv`, `figures/R05_*` |
| Source-count sensitivity | `results/r05_source_count_learning_curve_summary.csv` |
| Mechanical-domain distance | `results/r08_mechanical_domain_distance.csv`, `results/r08_distance_error_correlations.csv` |
| Coverage-aware source selection | `results/r08_coverage_source_selection_summary.csv`, `results/r26_joint_coverage_observability_*` |
| Campaign-balanced baselines | `results/r09_domain_balanced_global_metrics.csv` |
| Official-property expansion and failure labels | `data/processed/rc_ml_dataset_expanded_official_r10.csv`, `data/processed/failure_mode_labels_r10.csv`, `results/r10_r40_r41_*` |
| PEER XML damage and loading-context metadata | `data/processed/damage_protocol_labels_r11.csv`, `data/processed/damage_protocol_labels_valid83_r11.csv`, `results/r11_damage_protocol_*` |
| Mechanism observability and diagnostic upper bound | `results/r12_mechanism_metadata_maintext_table.csv`, `results/r14_mechanism_label_upper_bound_*`, `results/r15_*` |
| Validation-unit literature positioning | `results/r16_validation_unit_literature_matrix_v2.csv` |
| Target repair, source hierarchy and boundary probes | `results/r23_target_repair_*`, `results/r28_hierarchical_source_*`, `results/r29_boundary_external_like_probe_*` |
| Evidence-ceiling figure | `figures/Fig7_Evidence_Ceiling_redesign.*` |
| Verified public-data expansion | `data/processed/rc_ml_dataset_r30_verified_public_expansion_*.csv`, `results/r30_verified_public_expansion_*`, `figures/R31_verified_public_campaign_expansion_submission_ready.*` |
| R42 external-domain test and bounded deliverable | `results/r42_post_freeze_external_*`, `results/r42_headline_protocol_contrast_111_19.csv`, `results/r42_conformal_*`, `results/r42_deployable_*`, `figures/R42_Fig*` |

## Evidence Boundaries

- The primary manuscript evidence uses 79 specimens and 16 experimental campaigns.
- The official-property expansion identifies 83 valid targets across 20 source domains but includes four single-specimen boundary-extension domains; it is robustness and boundary evidence rather than the headline transfer chain.
- The verified public-data acquisition uses public PEER/NISEE links, parsed local specimen files and target-rule screening to form a 32-row post-freeze external-domain test before those rows are merged into the 111-specimen / 19-robust-source deliverable chain.
- The R42 bounded deliverable is a closed-form campaign-balanced sparse screening equation plus group-conformal conservative margins audited internally by campaign-wise LOGO and externally on the 32 post-freeze rows.
- Official PEER failure-code labels are coarse flexure/shear/flexure-shear classes, not full damage-observation records.
- PEER XML damage-event values and loading-context fields improve traceability, but full textual cyclic protocols and formal degradation criteria are not inferred from missing XML fields.
- Failure code and XML damage fields are diagnostic/post-test metadata only. They are not deployable pre-test predictors.
- Target-repair candidates are not admitted into the main target table when they require a signed-envelope or cycle-level target-definition change.
- Mixed-effect models are descriptive source-hierarchy diagnostics, not causal source-effect estimates.
- Boundary-extension rows are single-specimen probes, not a stable external-validation set.
- Empirical-formula outputs are supplementary stress tests until calibration-domain and input-definition matching is completed.
- Generated scientific figures are produced from real project data and scripts. AI-generated images are not used as scientific evidence.
