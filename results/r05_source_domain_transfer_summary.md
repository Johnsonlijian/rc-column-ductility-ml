# R05 Source-domain Transfer Analysis Summary

Date: 2026-06-01

## Data
- Specimens: 79
- Campaigns: 16
- Target ICC(1): 0.509

## LOGO transfer
- Best LOCO global point estimate: Lasso alpha1 + all R2 = 0.182, MAE = 2.825.
- Lasso alpha1 + all LOCO: R2 = 0.182, MAE = 2.825, bias = -0.025.
- Hardest held-out campaigns for Lasso alpha1 + all:
| held_out_campaign   |   n |   observed_mean |   predicted_mean |   MAE |   bias |   phys_shear_span_mean |   phys_axial_ratio_mean |
|:--------------------|----:|----------------:|-----------------:|------:|-------:|-----------------------:|------------------------:|
| graff_2001          |   4 |          12.536 |            6.834 | 5.702 | -5.702 |                  4.698 |                   0.081 |
| soderstrom_2001     |   4 |           8.858 |            7.342 | 4.471 | -1.516 |                  4.698 |                   0.020 |
| pujol_2002          |   2 |           0.750 |            5.002 | 4.252 |  4.252 |                  2.250 |                   0.086 |
| bri_na              |   6 |           9.507 |            8.524 | 3.770 | -0.983 |                  1.583 |                   0.135 |
| zhou_1985           |   3 |           1.610 |            5.038 | 3.428 |  3.428 |                  1.000 |                   0.733 |

## Source-count curve
The table below reports the best median R2 model at each number of source campaigns used for training:
|   n_train_groups | model              |   R2_median |   R2_q25 |   R2_q75 |   n_runs |
|-----------------:|:-------------------|------------:|---------:|---------:|---------:|
|               10 | Lasso alpha1 + all |       0.048 |   -0.306 |    0.178 |      100 |
|                8 | Lasso alpha1 + all |      -0.065 |   -0.318 |    0.146 |      100 |
|               12 | Lasso alpha1 + all |      -0.066 |   -0.553 |    0.196 |      100 |
|                6 | Dummy mean         |      -0.105 |   -0.329 |   -0.031 |      100 |
|                4 | Dummy mean         |      -0.144 |   -0.537 |   -0.029 |      100 |
|               14 | Lasso alpha1 + all |      -0.152 |   -1.038 |    0.159 |      100 |

## Source-bootstrap pairwise comparisons against dummy
| model                       | reference   |   delta_R2_mean |   delta_R2_q025 |   delta_R2_q975 |   P_delta_R2_gt_0 |   delta_MAE_mean |   delta_MAE_q025 |   delta_MAE_q975 |   P_delta_MAE_lt_0 |   n_reps |
|:----------------------------|:------------|----------------:|----------------:|----------------:|------------------:|-----------------:|-----------------:|-----------------:|-------------------:|---------:|
| Lasso alpha1 + all          | Dummy mean  |           0.290 |           0.143 |           0.415 |             1.000 |           -0.416 |           -0.774 |           -0.125 |              0.999 |     5000 |
| HistGBDT +physics L2=10     | Dummy mean  |           0.160 |          -0.099 |           0.477 |             0.902 |           -0.472 |           -0.916 |            0.006 |              0.973 |     5000 |
| ElasticNet alpha1 + physics | Dummy mean  |           0.108 |          -0.059 |           0.303 |             0.844 |           -0.132 |           -0.455 |            0.098 |              0.818 |     5000 |
| HistGBDT base               | Dummy mean  |          -0.018 |          -0.268 |           0.167 |             0.460 |           -0.041 |           -0.405 |            0.311 |              0.590 |     5000 |

## Feature taxonomy
| label                            | group                     |   icc1 | risk_level   | transfer_risk_basis                                                                                |
|:---------------------------------|:--------------------------|-------:|:-------------|:---------------------------------------------------------------------------------------------------|
| Shear-span ratio                 | Demand / geometry         |  0.987 | High         | Often fixed by a campaign's specimen geometry and target failure mode.                             |
| Concrete strength                | Section resistance        |  0.955 | High         | Material batches are campaign-specific.                                                            |
| Longitudinal reinforcement ratio | Section resistance        |  0.901 | High         | Campaign design matrices often sweep reinforcement ratios.                                         |
| Axial-load ratio                 | Demand / geometry         |  0.811 | High         | Campaigns frequently test discrete axial-load levels.                                              |
| Flexure index                    | Interaction / source risk |  0.734 | High         | High if source campaigns occupy narrow flexural-design regimes.                                    |
| Steel yield strength             | Section resistance        |  0.724 | High         | Steel grade varies by country, era and laboratory stock.                                           |
| Transverse reinforcement ratio   | Ductility mechanism       |  0.714 | High         | Detailing era and ratio definitions are heterogeneous; R04 warns definition mapping is unresolved. |
| Confinement index                | Ductility mechanism       |  0.626 | Medium-high  | Derived from rho_trans; vulnerable to source-specific reporting conventions.                       |
| Axial x confinement              | Interaction / source risk |  0.468 | Moderate     | Combines two campaign-structured variables.                                                        |

## Interpretation boundary
- These results support a mechanics-aware source-domain transfer narrative.
- They do not establish deployment-grade ductility prediction.
- The current feature set lacks failure-mode labels, loading-history descriptors and fully verified empirical-formula domains.
- `rho_trans` / confinement interpretation remains definition-sensitive per R04.