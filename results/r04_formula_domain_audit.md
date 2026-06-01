# R04 Formula Calibration-Domain Audit

Date: 2026-06-01

## Core Decision

The empirical-formula comparison must remain a bounded stress test. The original source domains and the current local formula implementations are not yet aligned well enough for a universal formula-versus-ML claim.

## Source-Domain Extraction

| model                                | primary_source                                                              | source_url                                     | verified_object_domain                                                                             | verified_sample_domain                                                                                                                                            | verified_numeric_ranges                                                                                                      | required_variables_for_fair_use                                                                                                                                                                         | current_table_evaluability                   | current_code_status                                 | fair_claim                                                                                                                                                                      |
|:-------------------------------------|:----------------------------------------------------------------------------|:-----------------------------------------------|:---------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------|:----------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Panagiotakos-Fardis (2001)           | ACI Structural Journal DOI 10.14359/10181                                   | https://doi.org/10.14359/10181                 | RC members: beams, columns and walls; deformations at yielding and ultimate.                       | Official abstract reports a database of more than 1000 tests; exact numerical calibration ranges were not available in the accessible official metadata.          | Not extractable from accessible official metadata; requires full-text/table extraction.                                      | Member type, loading protocol/failure mode, yield and ultimate curvature/deformation definitions, plastic-hinge length assumptions, confinement, axial load, reinforcement and geometry variables.      | NOT_EVALUABLE_NUMERIC_DOMAIN_NOT_EXTRACTED   | STRESS_TEST_SURROGATE_NOT_SOURCE_FAITHFUL_CERTIFIED | May be cited as a foundational deformation model; current pooled comparison must remain a stress test until full calibration ranges and formula definitions are re-extracted.   |
| Elwood-Moehle (2005)                 | Earthquake Spectra DOI 10.1193/1.1849774                                    | https://doi.org/10.1193/1.1849774              | RC columns with light transverse reinforcement; drift capacity at axial load failure.              | Official abstract reports calibration to 50 shear-critical columns and identifies axial load, transverse reinforcement and shear stress demand as key parameters. | Not extractable from accessible official metadata; requires full-text/table extraction.                                      | Failure mode/shear criticality, axial-load ratio, transverse reinforcement ratio definition, shear stress demand, drift-at-axial-failure definition, geometry.                                          | NOT_EVALUABLE_NUMERIC_DOMAIN_NOT_EXTRACTED   | STRESS_TEST_SURROGATE_NOT_SOURCE_FAITHFUL_CERTIFIED | May be used to motivate drift-capacity mechanics; do not claim failure of the model inside its shear-critical calibration domain without full domain filtering.                 |
| Haselton et al. PEER 2007/03         | PEER Report 2007/03 official PDF/page                                       | https://peer.berkeley.edu/publications/2007-03 | Rectangular RC columns, symmetric longitudinal reinforcement, flexural and flexure-shear failures. | 255 PEER column tests selected from the PEER Structural Performance Database: 220 flexural and 35 flexure-shear tests.                                            | P/Agfc 0-0.7; P/Pb 0-2.0; Ls/H 1.5-6.0; fc 20-120 MPa; fy 340-520 MPa; rho_long 0.015-0.043; s/d 0.1-0.6; rho_sh 0.002-0.02. | Section type, failure mode, symmetric reinforcement, axial-load ratio, shear-span ratio, fc, fy, longitudinal reinforcement ratio, stirrup spacing ratio s/d and transverse reinforcement ratio rho_sh. | PARTIALLY_EVALUABLE_AVAILABLE_VARIABLES_ONLY | STRESS_TEST_SURROGATE_NOT_SOURCE_FAITHFUL_CERTIFIED | Only a partial Haselton-domain screen is possible with the current table; missing failure mode, symmetric reinforcement, s/d and rho_sh prevent final in-domain classification. |
| ACI-style simplified ductility proxy | ACI 318 provision used in local script not yet pinned to exact clause/table |                                                | Not yet source-pinned.                                                                             | Not a calibrated predictive formula in the same sense as the three research models.                                                                               | Not applicable until the exact ACI provision and mapping from confinement requirement to ductility index are specified.      | Exact ACI 318 edition, clause, confinement requirement, axial load level, section type and mapping rule to displacement ductility.                                                                      | NOT_EVALUABLE_SOURCE_NOT_PINNED              | LOCAL_HEURISTIC_PROXY                               | Keep as a local code-inspired lower-complexity proxy, not as a named ACI empirical ductility formula.                                                                           |

## Haselton Partial Domain Screen

| status                                     |   n |
|:-------------------------------------------|----:|
| PARTIAL_OUT_OF_DOMAIN_OR_AMBIGUOUS         |  68 |
| PARTIAL_COMPATIBLE_MISSING_CRITICAL_FIELDS |  11 |

- Specimens with a fraction-style transverse-ratio warning: 51.
- No specimen is labelled fully `IN_DOMAIN` because failure mode, reinforcement symmetry, stirrup spacing ratio and source-defined transverse reinforcement ratio are not present in the current model-ready table.

## Current Dataset Ranges

| variable           | label                                    |   n |      min |      p25 |   median |      p75 |      max |
|:-------------------|:-----------------------------------------|----:|---------:|---------:|---------:|---------:|---------:|
| fc_MPa             | Concrete strength, MPa                   |  79 |  18.9    |  29.5    |  31.6    |  39.65   | 109.5    |
| fy_long_MPa        | Longitudinal steel yield, MPa            |  79 | 296      | 366      | 382      | 446      | 506      |
| rho_long           | Longitudinal reinforcement ratio         |  79 |   0.0046 |   0.0213 |   0.0257 |   0.0353 |   0.0513 |
| rho_trans          | Transverse reinforcement ratio as stored |  79 |   0      |   0.015  |   0.51   |   1.02   |   4.27   |
| phys_axial_ratio   | Axial-load ratio P/Agfc                  |  79 |   0      |   0.0797 |   0.1374 |   0.2592 |   0.9003 |
| L_over_h           | Shear-span/aspect ratio proxy L/H        |  79 |   1      |   1.5    |   2      |   4.349  |   6.5574 |
| ductility_estimate | Observed displacement ductility          |  79 |   0.4341 |   3.0511 |   5.2306 |   7.8739 |  16.7139 |

## Fairness and Claim Boundary

1. Panagiotakos-Fardis and Elwood-Moehle cannot yet be specimen-filtered from official open metadata alone; full-text table extraction is still required.
2. Haselton can be screened only partially from available columns; the missing critical fields prevent an in-domain performance claim.
3. The current formula functions in `scripts/run_physics_constrained_ml.py` should be called stress-test surrogates until each equation and input definition is re-implemented from the primary source.
4. The manuscript may state that un-recalibrated formula surrogates perform poorly on the heterogeneous pooled table, but must not state that the original formulas fail within their calibration domains.

## Full-Text Extraction Packet

| Source | Required extraction before final formula benchmark |
|---|---|
| Panagiotakos-Fardis (2001) | exact equations, member/failure-mode subsets, variable definitions, numerical ranges or database table summaries |
| Elwood-Moehle (2005) | 50-column database table, shear-critical inclusion rules, axial-load/shear-stress/transverse-reinforcement ranges, drift-capacity definition |
| Haselton et al. PEER 2007/03 | map project columns to report variables: failure mode, reinforcement symmetry, s/d and rho_sh; then rerun in-domain subset |
| ACI-style proxy | pin exact ACI 318 edition and clause; define whether it is a design requirement, not a predictive ductility model |