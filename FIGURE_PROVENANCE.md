# Figure Provenance

## Rule

Submission-facing scientific figures in this repository must be generated from real project data and reproducible scripts. Conceptual schematics, if used, must be explicitly labelled as conceptual and must not be treated as empirical evidence. AI-generated images are not used as scientific evidence.

## Main Figure Families

| Figure family | Source data | Evidence role |
|---|---|---|
| Campaign-domain atlas | Primary processed dataset and campaign-level descriptor summaries | Shows campaigns as mechanical source domains |
| LOGO transfer map | Leave-one-campaign-out predictions and campaign metrics | Shows source-dependent transfer errors |
| Mechanical-domain distance diagnostics | Campaign centroids, distance metrics and LOGO errors | Locates edge-like held-out domains |
| Mechanical-regime proxy map | Mechanical descriptor PCA and campaign-level proxy labels | Provides regime-oriented transfer diagnostics without claiming observed failure mode |
| Coverage-aware source selection | Source-selection experiments and coverage-gap summaries | Supports database-design interpretation |
| Engineering feature taxonomy | Feature definitions and campaign ICC values | Links engineering descriptors to source-structured transfer risk |
| Evidence-ceiling synthesis | Target-repair audit, hierarchy models, source-selection outputs and boundary probes | Summarizes target-definition, source-effect and boundary-probe limits |
| Verified public-data expansion | Public PEER/NISEE link registry, parsed local specimen files, verified target-rule screening and LOGO outputs | Tests whether real public campaign expansion strengthens robustness while preserving the bounded transfer claim |

## Boundary Statements

- Earlier conceptual or exploratory sketches should not be used as submission evidence unless explicitly labelled as conceptual.
- Figures reporting mechanical-regime proxies do not establish causal failure-mode rankings.
- Post-test failure and XML damage metadata are audit/context metadata and are not deployable pre-test predictors.
- Boundary-extension rows are single-specimen probes and should not be presented as a stable external-validation set.
- The R31 verified public-data expansion figure is a robustness synthesis for the 111/19 derived chain; it should not be read as independent external validation.
- R42_Fig1-R42_Fig4 are generated from R42 analysis outputs. They summarize the three-stage framework, expanded-chain validation contrast, post-freeze external-domain test and bounded conservative deliverable. They are script-generated scientific/technical figures, not AI-generated evidence.
- Source data and scripts are included in the reproducibility repository for traceability.
