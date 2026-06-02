# rc-column-ductility-ml

Source-aware machine learning diagnostics for RC column displacement ductility prediction.

This repository accompanies the manuscript:  
**"RC column ductility transfer across cyclic-test campaigns: a mechanical source-domain validation study"**

## Overview

Machine learning models trained on pooled structural engineering datasets often achieve deceptively high test-set performance when evaluated with random cross-validation. This repository demonstrates that for hierarchical experimental databases—where specimens cluster within distinct experimental campaigns—random evaluation protocols systematically inflate performance estimates. We provide a complete analysis pipeline and benchmark for source-aware ML validation in structural engineering.

### Key findings

- **Random K-fold CV inflates R² by ΔR² ≈ 0.395** compared to source-aware grouped CV for HistGBDT
- **Campaign hierarchy is substantial** (ICC(1) ≈ 0.501), so specimen-level random splits are not a valid transfer test
- **Campaign hierarchy also appears in key predictors**: R03 feature ICCs show strong source-domain structure for shear-span ratio, concrete strength, reinforcement ratios and axial-load ratio
- **Low-complexity and regularized models partly mitigate transfer failure**, but group-bootstrap intervals still cross zero for absolute positive R²
- Empirical formulas are retained as **bounded full-pool stress-test surrogates** until equation-level reimplementation, original calibration-domain extraction and input-definition checks are completed
- **R04 reference audit passes metadata authenticity** for the 48-entry source bank, while final manuscript use still requires claim-by-claim citation insertion
- **R10 official-property expansion audit** identifies 83 valid ductility targets across 20 source domains, including four single-specimen boundary-extension domains; the primary 79/16 LOGO evidence chain remains the main claim basis
- **R10 official PEER failure-mode labels** are provided for all 83 valid expanded targets: 43 flexure, 25 shear and 15 flexure-shear
- **R11 PEER XML metadata audit** extracts damage-event fields and loading-context metadata for all 83 valid expanded targets; full textual cyclic protocols and explicit degradation criteria remain outside the accessible XML fields
- **R17 hard-increment diagnostics** show that 36 target-repair candidates require a target-rule change, mixed-effect models retain substantial campaign source effects, and four boundary-extension rows are probes rather than external validation
- **R18 evidence-compression tables** make the claim boundary explicit: the primary 79/16 transfer chain, 83/20 audit, mechanism observability, target consistency, mixed-effect hierarchy and source-design probes support different levels of inference

## Repository structure

```
.
├── README.md                    # This file
├── VERIFIED_REFERENCES_R04_CLEAN.md # Metadata-authenticated reference bank
├── requirements.txt             # Python dependencies
├── LICENSE                      # MIT License
├── .gitignore                   # Git ignore rules
├── data/
│   └── processed/
│       └── rc_ml_dataset.csv    # Processed dataset (79 specimens, 16 campaigns)
├── scripts/
│   ├── 00_extract_peer_spd.py           # PEER Structural Performance Database extraction
│   ├── 01_merge_rc_for_ml.py            # Merge hysteretic data with specimen properties
│   ├── 02_run_physics_constrained_ml.py # Main ML analysis pipeline
│   ├── 03_run_extended_analyses.py      # Supplementary diagnostics (LOGO, ICC, bootstrap)
│   ├── 04_figure_style.py               # Shared plot settings and color schemes
│   ├── 05_plot_figures.py               # All manuscript figures
│   ├── 06_build_reproducibility.py      # Reproducibility package builder
│   ├── run_r02_method_hardening.py      # R02 baselines, LOGO, bootstrap, stability
│   ├── run_r03_campaign_structure_audit.py # R03 campaign/source-domain ICC analysis
│   ├── run_r03_empirical_formula_audit.py  # R03 real-data formula stress-test scaffold
│   ├── run_r04_reference_audit.py          # R04 reference authenticity and cleanup audit
│   ├── run_r04_formula_domain_audit.py     # R04 formula calibration-domain gate
│   └── run_r04_realdata_figures.py         # R04 real-data figure replacements
├── results/
│   ├── r02_method_hardening_performance.csv
│   ├── r02_group_bootstrap_r2_ci.csv
│   ├── r02_group_bootstrap_delta_ci.csv
│   ├── r02_lasso_feature_stability.csv
│   ├── r03_feature_campaign_icc.csv
│   ├── r03_empirical_formula_stress_test_metrics.csv
│   ├── r04_reference_audit.md
│   ├── r04_formula_domain_audit.md
│   └── r04_formula_domain_specimen_flags.csv
└── figures/                      # Generated manuscript figures (PNG + PDF)
```

## Installation

```bash
# Clone the repository
git clone https://github.com/Johnsonlijian/rc-column-ductility-ml.git
cd rc-column-ductility-ml

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Quick start: reproduce all results

```bash
# Run the full analysis pipeline
cd scripts
python 00_extract_peer_spd.py    # Extract data from PEER SPD
python 01_merge_rc_for_ml.py     # Merge with specimen properties
python 02_run_physics_constrained_ml.py  # Main ML analysis
python 03_run_extended_analyses.py       # Supplementary diagnostics
python run_r02_method_hardening.py       # R02 leakage-safe baselines and figures
python run_r03_campaign_structure_audit.py # R03 source-domain feature ICCs
python run_r03_empirical_formula_audit.py  # R03 formula stress-test scaffold
python run_r04_reference_audit.py          # R04 reference/source metadata gate
python run_r04_formula_domain_audit.py     # R04 formula-domain fairness gate
python run_r04_realdata_figures.py         # R04 real-data replacement figures
python run_r05_source_domain_transfer.py   # R05 LOGO source-domain transfer
python run_r08_eesd_transfer_risk_increment.py # R08 transfer-risk and coverage diagnostics
python run_r09_domain_aware_baselines.py   # R09 campaign-balanced Lasso/Ridge baselines
python run_r10_r40_r41_official_expansion_failure_labels.py # R10 official expansion and failure labels
python run_r11_peer_xml_damage_protocol_labels.py # R11 PEER XML damage/protocol metadata
python run_r12_r15_mechanism_observability_diagnostics.py # R12-R16 mechanism observability
python run_r17_eesd_hard_increment.py # R17 target audit, source design, hierarchy and boundary probes
python run_r18_eesd_structure_evidence_compression.py # R18 evidence hierarchy and Results compression
python 05_plot_figures.py                 # Generate all figures
```

### Data requirements

The analysis requires access to the PEER Structural Performance Database (SPD). If you have the processed dataset (`data/processed/rc_ml_dataset.csv`), you can skip directly to Step 02.

The processed dataset contains 79 valid-group RC column specimens from 16 experimental campaigns with 12 base features and 8 physics-derived features. The raw PEER SPD files are not redistributed in this repository.

The derived hysteresis feature table `data/features/rc_hysteresis_features_yield70.csv` is redistributed because later audits need the precomputed local backbone, peak and energy features without redistributing raw force-displacement histories.

R10 adds a derived official-property expansion audit (`data/processed/rc_ml_dataset_expanded_official_r10.csv`) and an official failure-mode label table (`data/processed/failure_mode_labels_r10.csv`). The raw PEER/NISEE property files used for the audit are not redistributed; obtain them from the PEER SPD download page before rerunning the R10 script from raw official files.

R11 adds derived XML metadata labels (`data/processed/damage_protocol_labels_r11.csv` and `data/processed/damage_protocol_labels_valid83_r11.csv`). The script can fetch PEER/NISEE XML detail records from the official display endpoint, but raw XML detail files are not redistributed in this repository.

## Figure provenance

Only figures generated from repository source data and scripts should be used as scientific evidence. Conceptual schematics must be labelled as such. R04 adds real-data replacements for previous mock/synthetic feature, generalization-gap and synthesis sketches:

- `figures/R04_feature_transfer_realdata.*`
- `figures/R04_group_error_realdata.*`
- `figures/R04_source_aware_synthesis_realdata.*`

Earlier mock/synthetic figure sketches should not be treated as submission evidence.

## Dependencies

- Python ≥ 3.10
- numpy ≥ 1.24
- pandas ≥ 2.0
- scikit-learn ≥ 1.3
- matplotlib ≥ 3.7
- jupyter (optional, for exploration)

See `requirements.txt` for the complete list with locked versions.

## Citation

If you use this code or dataset in your research, please cite:

```
Ren, L. RC column ductility transfer across cyclic-test campaigns: a
mechanical source-domain validation study. (2026).
```

## License

MIT License. See `LICENSE` for details.

## Author

Lijian Ren  
School of Civil Engineering, Inner Mongolia University of Technology  
ORCID: [0000-0003-1629-4368](https://orcid.org/0000-0003-1629-4368)  
Email: renlijian@imut.edu.cn

## Data availability

The processed RC column dataset is included in `data/processed/rc_ml_dataset.csv`. The full PEER Structural Performance Database is publicly available at: https://nisee.berkeley.edu/spd/

## R05 source-domain transfer update

R05 reframes the repository around experimental campaigns as mechanical source domains. It adds:

- `scripts/run_r05_source_domain_transfer.py`
- `results/r05_campaign_domain_atlas.csv`
- `results/r05_campaign_feature_icc.csv`
- `results/r05_logo_global_metrics.csv`
- `results/r05_logo_campaign_transfer_map.csv`
- `results/r05_logo_pairwise_source_bootstrap.csv`
- `results/r05_source_count_learning_curve.csv`
- `results/r05_source_count_learning_curve_summary.csv`
- `results/r05_feature_taxonomy.csv`
- `figures/R05_campaign_domain_atlas.*`
- `figures/R05_logo_transfer_map.*`
- `figures/R05_source_count_learning_curve.*`
- `figures/R05_feature_taxonomy.*`
- `FIGURE_PROVENANCE_AUDIT_R05.md`

Headline R05 result: strict leave-one-campaign-out transfer remains fragile. `Lasso alpha1 + all` gives the best LOGO point estimate by R2 (R2 = 0.182, MAE = 2.825), with source-level paired bootstrap showing relative improvement over dummy (Delta R2 = +0.290 [0.143, 0.415]; Delta MAE = -0.416 [-0.774, -0.125]). This is evidence for a bounded low-capacity transfer signal, not deployment-grade ductility prediction.

## R08 EESD transfer-risk increment

R08 adds mechanics-aware transfer-risk and database-design diagnostics for the EESD-oriented manuscript version:

- `scripts/run_r08_eesd_transfer_risk_increment.py`
- `results/r08_mechanical_domain_distance.csv`
- `results/r08_distance_error_correlations.csv`
- `results/r08_mechanical_regime_proxy_by_campaign.csv`
- `results/r08_regime_proxy_transfer_summary.csv`
- `results/r08_coverage_source_selection_raw.csv`
- `results/r08_coverage_source_selection_summary.csv`
- `results/r08_candidate_extension_pool_audit.csv`
- `figures/R08_mechanical_domain_distance_transfer_risk.*`
- `figures/R08_failure_regime_proxy_transfer.*`
- `figures/R08_coverage_aware_source_selection.*`

The primary R08 analysis is filtered to the same 79-specimen, 16-campaign evidence chain as the LOGO manuscript results. Four additional single-specimen processed source groups are recorded as candidate extensions only. Mechanical-domain distance is treated as a diagnostic map rather than a deterministic error predictor; coverage-aware source selection is used to support future database-design guidance, not to claim deployment-grade ductility prediction.

## R09 domain-aware baseline check

R09 adds a minimal source-weighting baseline:

- `scripts/run_r09_domain_aware_baselines.py`
- `results/r09_domain_balanced_oof_predictions.csv`
- `results/r09_domain_balanced_campaign_metrics.csv`
- `results/r09_domain_balanced_global_metrics.csv`
- `results/r09_domain_balanced_deltas.csv`

Campaign-balanced Lasso modestly improves LOGO point estimates relative to specimen-weighted Lasso, while campaign-balanced Ridge worsens. The intended interpretation is bounded: equal source weighting can help a sparse learner slightly, but source weighting alone does not solve source-domain transfer.

## R10 official expansion and failure-mode labels

R10 completes the previously deferred data-expansion and failure-mode-labelling audit:

- `scripts/run_r10_r40_r41_official_expansion_failure_labels.py`
- `data/processed/rc_ml_dataset_expanded_official_r10.csv`
- `data/processed/failure_mode_labels_r10.csv`
- `results/r10_r40_r41_*.csv`
- `figures/R10_R40_R41_official_expansion_failure_labels.*`

The audit loads PEER/NISEE official rectangular and spiral property tables, merges them with local hysteresis-derived ductility targets, and extracts official failure codes. It identifies 83 valid targets across 20 source domains, four boundary-extension singleton domains, and 36 property-matched rows that remain target-repair candidates. The expanded 83/20 LOGO robustness check remains modest (best pooled R2 = 0.147), so the primary manuscript claim stays bounded: the expansion strengthens provenance and mechanism labelling, but does not solve source-domain transfer.

## R11 PEER XML damage/protocol metadata

R11 adds a finer metadata audit using PEER/NISEE XML detail records:

- `scripts/run_r11_peer_xml_damage_protocol_labels.py`
- `data/processed/damage_protocol_labels_r11.csv`
- `data/processed/damage_protocol_labels_valid83_r11.csv`
- `results/r11_damage_protocol_*.csv`
- `figures/R11_PEER_XML_damage_protocol_audit.*`

For the 83 valid expanded targets, XML detail records, damage blocks and force-displacement data links are available for all specimens. Positive damage-event values occur in 16 specimens. XML provides test configuration and P-D code, but not full textual cyclic loading protocols or explicit degradation criteria for every specimen; those fields are therefore reported as evidence boundaries rather than inferred.

## R12-R15 mechanism-observability diagnostics

R12-R15 convert the official failure-code and XML metadata into a main-text mechanism audit, diagnostic upper-bound tests and a source-design rule:

- `scripts/run_r12_r15_mechanism_observability_diagnostics.py`
- `results/r12_mechanism_metadata_maintext_table.csv`
- `results/r14_mechanism_label_upper_bound_*.csv`
- `results/r15_mechanism_observability_by_campaign.csv`
- `results/r15_observability_transfer_association.csv`
- `results/r16_validation_unit_literature_matrix_v2.csv`
- `figures/R12_R15_mechanism_observability_diagnostic.*`

The key result is intentionally bounded. With campaign-balanced LOGO, pre-test-only Lasso gives R2 = 0.052 and MAE = 2.923 on the 83/20 audit set. Adding official failure code alone is unchanged; adding XML damage flags or all mechanism labels gives R2 = 0.063 but MAE = 2.969, and source-level bootstrap intervals cross no-effect. Failure code and damage fields are therefore treated as post-test audit/context metadata, not deployable predictors.

## R17 EESD hard-increment diagnostics

R17 adds target-repair, source-design, hierarchy and boundary-probe checks for the EESD-oriented manuscript version:

- `scripts/run_r17_eesd_hard_increment.py`
- `data/features/rc_hysteresis_features_yield70.csv`
- `results/r23_target_repair_candidates_audit.csv`
- `results/r23_target_repair_summary.csv`
- `results/r26_joint_coverage_observability_source_selection_raw.csv`
- `results/r26_joint_coverage_observability_source_selection_summary.csv`
- `results/r26_coverage_observability_error_association.csv`
- `results/r17_top_r26_campaign_balanced_strategies.csv`
- `results/r28_hierarchical_source_effect_models.csv`
- `results/r28_hierarchical_source_random_effects.csv`
- `results/r29_boundary_external_like_probe_predictions.csv`
- `results/r29_boundary_external_like_probe_summary.csv`
- `figures/R17_EESD_hard_increment_hierarchy_design_probe.*`

The key result is deliberately conservative. All 36 target-repair candidates require a target-definition change and are not admitted under the current positive-backbone rule. Across source-selection runs, the remaining mechanical coverage gap has only a weak-to-moderate positive association with MAE (Spearman rho = 0.235 under campaign-balanced fitting and 0.301 under specimen weighting). In the mechanical-core mixed model, fixed effects give marginal R2 = 0.205 while fixed plus random source effects give conditional R2 = 0.528, confirming substantial campaign hierarchy. The four official boundary-extension singletons are evaluated as probes; their MAE is worse than the dummy baseline under the campaign-balanced sparse model, so they document boundaries rather than external predictive skill.

## R18 evidence hierarchy and structure compression

R18 adds manuscript-facing evidence hierarchy and claim-boundary tables without adding new samples, targets, models or synthetic data:

- `scripts/run_r18_eesd_structure_evidence_compression.py`
- `results/r18_evidence_hierarchy_claim_boundary.csv`
- `results/r18_mechanism_observability_maintext.csv`
- `results/r18_hierarchical_source_effect_maintext.csv`
- `results/r18_validation_unit_literature_matrix_maintext.csv`
- `results/r18_results_structure_map.csv`

The central R18 interpretation is that RC-column ductility transfer across cyclic-test campaigns is bounded by mechanical source coverage, mechanism observability and target-definition consistency. The R18 tables separate the primary 79/16 transfer evidence from the 83/20 official-property audit, mechanism-observability audit, target-repair boundary, mixed-effect hierarchy and source-design/boundary-probe diagnostics.
