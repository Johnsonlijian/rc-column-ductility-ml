# R03 Empirical Formula Domain Audit Scaffold

Date: 2026-06-01

## Decision

This is a real-data stress test using the current 79 labelled PEER-derived specimens and the formula implementations in `scripts/run_physics_constrained_ml.py`. It is not yet a final calibration-domain audit because the original formula calibration ranges have not been re-extracted from the source papers.

Submission-facing wording must therefore remain bounded: the formulas perform poorly when applied as un-recalibrated stress-test baselines to the heterogeneous pooled dataset, but the manuscript must not claim that they universally fail inside their intended domains.

## Stress-Test Metrics

| formula             |   n |        r2 |     rmse |     mae |   median_pred_obs_ratio |   mean_pred_obs_ratio |   p10_ratio |   p90_ratio |
|:--------------------|----:|----------:|---------:|--------:|------------------------:|----------------------:|------------:|------------:|
| ACI 318 simplified  |  79 |   -0.5048 |   4.6255 |  3.7435 |                  1.3721 |                2.3728 |      0.5052 |      4.1431 |
| Elwood-Moehle       |  79 |  -25.2739 |  19.328  | 14.9905 |                  3.2993 |                6.3227 |      0.9219 |     13.0703 |
| Haselton CP         |  79 | -444.009  |  79.5442 | 68.0589 |                 12.3321 |               22.9362 |      3.9304 |     41.5282 |
| Panagiotakos-Fardis |  79 | -740.322  | 102.666  | 83.2629 |                 16.018  |               26.4836 |      0.7897 |     47.5559 |

## Observed Dataset Ranges

| variable           | label                      |   n |      min |      p25 |   median |      p75 |      max |
|:-------------------|:---------------------------|----:|---------:|---------:|---------:|---------:|---------:|
| fc_MPa             | Concrete strength, MPa     |  79 |  18.9    |  29.5    |  31.6    |  39.65   | 109.5    |
| fy_long_MPa        | Long. steel yield, MPa     |  79 | 296      | 366      | 382      | 446      | 506      |
| rho_long           | Long. reinforcement ratio  |  79 |   0.0046 |   0.0213 |   0.0257 |   0.0353 |   0.0513 |
| rho_trans          | Trans. reinforcement ratio |  79 |   0      |   0.015  |   0.51   |   1.02   |   4.27   |
| phys_axial_ratio   | Axial-load ratio           |  79 |   0      |   0.0797 |   0.1374 |   0.2592 |   0.9003 |
| phys_shear_span    | Shear-span ratio           |  79 |   1      |   1.5    |   2      |   4.349  |   6.5574 |
| phys_confinement   | Confinement index          |  79 |   0.0004 |   0.2079 |   6.5278 |  12.3103 |  64.4528 |
| ductility_estimate | Observed ductility         |  79 |   0.4341 |   3.0511 |   5.2306 |   7.8739 |  16.7139 |

## Remaining Gate

Extract the original calibration variables and ranges from Panagiotakos-Fardis (2001), Elwood-Moehle (2005), Haselton/PEER reports, and the ACI provision being used. Then label each specimen as in-domain, boundary, out-of-domain, or not-evaluable before making any formula-versus-ML claim.