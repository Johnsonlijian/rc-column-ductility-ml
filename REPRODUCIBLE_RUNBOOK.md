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

For R10, place the PEER/NISEE official `rectangular_properties.txt` and
`spiral_properties.txt` files under `data/external/peer_spd_official/` before
rerunning the script from raw official tables. These raw third-party files are
not included in the public repository.

For R11, the script fetches PEER/NISEE XML detail records from the official
display endpoint when local XML files are absent. Raw XML detail files are
not included in the public repository; derived label tables are included.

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
```

## Key outputs

- R05 LOGO transfer: `results/r05_logo_global_metrics.csv`, `results/r05_logo_campaign_transfer_map.csv`
- R05 source-count curve: `results/r05_source_count_learning_curve_summary.csv`
- R08 mechanical-domain distance: `results/r08_mechanical_domain_distance.csv`
- R08 regime-proxy summary: `results/r08_regime_proxy_transfer_summary.csv`
- R08 coverage-aware source selection: `results/r08_coverage_source_selection_summary.csv`
- R08 figures: `figures/R08_*`
- R09 campaign-balanced baseline: `results/r09_domain_balanced_global_metrics.csv`
- R10 official-property expansion and failure labels: `data/processed/rc_ml_dataset_expanded_official_r10.csv`, `data/processed/failure_mode_labels_r10.csv`, `results/r10_r40_r41_*`, `figures/R10_R40_R41_official_expansion_failure_labels.*`
- R11 PEER XML damage/protocol labels: `data/processed/damage_protocol_labels_r11.csv`, `data/processed/damage_protocol_labels_valid83_r11.csv`, `results/r11_damage_protocol_*`, `figures/R11_PEER_XML_damage_protocol_audit.*`
- R12 mechanism metadata table: `results/r12_mechanism_metadata_maintext_table.csv`
- R14 mechanism-label diagnostic upper-bound: `results/r14_mechanism_label_upper_bound_*`
- R15 mechanism observability: `results/r15_mechanism_observability_by_campaign.csv`, `results/r15_observability_transfer_association.csv`, `figures/R12_R15_mechanism_observability_diagnostic.*`
- R16 validation-unit literature matrix v2: `results/r16_validation_unit_literature_matrix_v2.csv`
- R17 target repair, hierarchy and boundary probes: `results/r23_target_repair_*`, `results/r26_joint_coverage_observability_*`, `results/r26_coverage_observability_error_association.csv`, `results/r28_hierarchical_source_*`, `results/r29_boundary_external_like_probe_*`, `figures/R17_EESD_hard_increment_hierarchy_design_probe.*`

## Evidence boundaries

- The primary manuscript evidence uses 79 specimens and 16 experimental campaigns.
- R10 promotes four single-specimen processed source groups to official boundary-extension rows after PEER/NISEE property-table matching, but they remain outside the primary 79/16 LOGO claim because each added source domain has only one valid target.
- Official PEER failure-code labels are coarse flexure/shear/flexure-shear classes, not full damage-observation records.
- R11 extracts PEER XML damage-event values and loading-context fields, but full textual cyclic protocols and formal degradation criteria are not inferred from missing XML fields.
- R12-R15 use failure code and XML damage fields as diagnostic/post-test metadata only. They are not deployable pre-test predictors.
- R16 is a conservative literature-positioning matrix. Strong article-by-article statements about validation protocol require a final full-text methods audit.
- R17 target-repair candidates are not admitted into the main target table when they require a signed-envelope or cycle-level target-definition change.
- R17 mixed-effect models are descriptive source-hierarchy diagnostics, not causal source-effect estimates.
- R17 boundary-extension rows are single-specimen probes, not a stable external-validation set.
- Empirical-formula outputs are supplementary stress tests until calibration-domain and input-definition matching is completed.
- Generated scientific figures are produced from real project data and scripts; AI-generated images are not used as scientific evidence.
