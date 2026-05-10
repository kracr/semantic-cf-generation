# SCE Final Report: Validation Results

This report validates the SCE pipeline utilizing true `owlready2` parsing logic against medical disjointness bounds (e.g., Stable vs Septic Shock restrictions in OWL).


## Evaluation Metrics for y_vaso

| target   |   patient_idx |   sce_validity |   dice_validity |   sce_plausibility |   dice_plausibility |   sce_time_ms |   dice_time_ms |    sce_ovs |   baseline_ovs |   sce_l1 |   dice_l1 |   sce_l2 |   dice_l2 |   sce_sparsity |   dice_sparsity |
|:---------|--------------:|---------------:|----------------:|-------------------:|--------------------:|--------------:|---------------:|-----------:|---------------:|---------:|----------:|---------:|----------:|---------------:|----------------:|
| y_vaso   |         42956 |              1 |               0 |           -382.88  |         -12005.4    |          2059 |            322 | 0.0533779  |       0.485042 |  3.61243 | 0.440408  |  1.26807 | 0.350766  |             10 |               2 |
| y_vaso   |         36320 |              1 |               0 |           -495.589 |           -808.708  |          1197 |            288 | 0.00380456 |       0.359789 |  4.42251 | 0.0878217 |  1.56357 | 0.0878217 |             10 |               1 |
| y_vaso   |         16502 |              1 |               0 |           -378.798 |             -6.7733 |          1356 |            298 | 0.0532643  |       0.336205 |  4.56467 | 0.141076  |  1.60953 | 0.127129  |             10 |               2 |
| y_vaso   |         61422 |              1 |               0 |           -392.938 |              1.8634 |          1260 |            297 | 0.0531114  |       0.336389 |  4.03395 | 0.550201  |  1.4559  | 0.400784  |             10 |               2 |

### Feature Transitions (Original vs SCE)

#### Patient 42956
| Feature                |   Original Value |   Generated Value |
|:-----------------------|-----------------:|------------------:|
| gender_F               |             1    |              1    |
| gender_M               |             0    |              0    |
| age                    |            74    |             74    |
| heart_rate             |           113.42 |            164.57 |
| mean_arterial_pressure |            78.79 |             37.5  |
| systolic_bp            |           113.17 |             59.67 |
| resp_rate              |            24.6  |             44.43 |
| spo2                   |            96.9  |            100    |
| temperature            |            37.13 |             39.95 |
| lactate                |             1.9  |          11880.7  |
| creatinine             |             1.68 |             20.8  |
| hemoglobin             |            10.6  |             20    |
| bicarbonate            |            23.8  |              6.65 |

#### Patient 36320
| Feature                |   Original Value |   Generated Value |
|:-----------------------|-----------------:|------------------:|
| gender_F               |             1    |              1    |
| gender_M               |             0    |              0    |
| age                    |            69    |             69    |
| heart_rate             |            83    |            164.57 |
| mean_arterial_pressure |            78.23 |             37.5  |
| systolic_bp            |           117.22 |             59.67 |
| resp_rate              |            18.64 |             44.43 |
| spo2                   |            96.91 |            100    |
| temperature            |            36.83 |             31.22 |
| lactate                |             1.6  |           8854.55 |
| creatinine             |             0.67 |             22.26 |
| hemoglobin             |            11.7  |             20    |
| bicarbonate            |            27.33 |              6.65 |

#### Patient 16502
| Feature                |   Original Value |   Generated Value |
|:-----------------------|-----------------:|------------------:|
| gender_F               |             1    |              1    |
| gender_M               |             0    |              0    |
| age                    |            55    |             55    |
| heart_rate             |            73.06 |            164.57 |
| mean_arterial_pressure |            99.56 |             37.5  |
| systolic_bp            |           152.39 |             59.67 |
| resp_rate              |            16.28 |             44.43 |
| spo2                   |            95.83 |            100    |
| temperature            |            37.15 |             39.95 |
| lactate                |             1.7  |          12246.5  |
| creatinine             |             0.85 |             20.95 |
| hemoglobin             |            12.45 |             20    |
| bicarbonate            |            25.5  |              6.65 |

#### Patient 61422
| Feature                |   Original Value |   Generated Value |
|:-----------------------|-----------------:|------------------:|
| gender_F               |             1    |              1    |
| gender_M               |             0    |              0    |
| age                    |            91    |             91    |
| heart_rate             |            73.19 |            164.57 |
| mean_arterial_pressure |            72.43 |             37.5  |
| systolic_bp            |           109.98 |             59.67 |
| resp_rate              |            19.05 |             44.43 |
| spo2                   |            96.71 |            100    |
| temperature            |            36.58 |             39.95 |
| lactate                |             2.3  |          11356.7  |
| creatinine             |             1.4  |             20.98 |
| hemoglobin             |             9.87 |             20    |
| bicarbonate            |            20.5  |              6.65 |


## Evaluation Metrics for y_vent

| target   |   patient_idx |   sce_validity |   dice_validity |   sce_plausibility |   dice_plausibility |   sce_time_ms |   dice_time_ms |    sce_ovs |   baseline_ovs |   sce_l1 |   dice_l1 |   sce_l2 |   dice_l2 |   sce_sparsity |   dice_sparsity |
|:---------|--------------:|---------------:|----------------:|-------------------:|--------------------:|--------------:|---------------:|-----------:|---------------:|---------:|----------:|---------:|----------:|---------------:|----------------:|
| y_vent   |         39657 |              0 |               0 |           -862.796 |          -216.335   |          1342 |            350 | 0.00103103 |       0.103132 |  4.45288 |   1.68591 |  1.65338 |  1.04207  |              9 |               4 |
| y_vent   |         20509 |              0 |               0 |           -835.854 |           -55.8837  |          1389 |            428 | 0.00167797 |       0.279201 |  4.99686 |   2.32493 |  1.84165 |  1.06501  |              9 |               5 |
| y_vent   |         20375 |              0 |               0 |           -846.904 |            -8.73369 |          1542 |            442 | 0.0010724  |       0.354112 |  4.45058 |   1.45373 |  1.63317 |  0.729901 |              9 |               6 |
| y_vent   |         17892 |              0 |               0 |           -552.565 |           -23.5825  |          1437 |            378 | 0.0491309  |       0.317996 |  4.16266 |   1.09924 |  1.618   |  0.621754 |              9 |               4 |

### Feature Transitions (Original vs SCE)

#### Patient 39657
| Feature                |   Original Value |   Generated Value |
|:-----------------------|-----------------:|------------------:|
| gender_F               |             0    |              0    |
| gender_M               |             1    |              1    |
| age                    |            71    |             71    |
| heart_rate             |            67.04 |            164.57 |
| mean_arterial_pressure |            68.13 |             41.71 |
| systolic_bp            |           100.33 |             59.67 |
| resp_rate              |            17.83 |             44.43 |
| spo2                   |            95.67 |             99.72 |
| temperature            |            36.12 |             31.2  |
| lactate                |             1.7  |              0.2  |
| creatinine             |             0.7  |             31.35 |
| hemoglobin             |            13.23 |             20    |
| bicarbonate            |            27    |             49    |

#### Patient 20509
| Feature                |   Original Value |   Generated Value |
|:-----------------------|-----------------:|------------------:|
| gender_F               |             1    |              1    |
| gender_M               |             0    |              0    |
| age                    |            58    |             58    |
| heart_rate             |            74    |            164.57 |
| mean_arterial_pressure |           100.08 |             84.28 |
| systolic_bp            |           156.5  |             59.67 |
| resp_rate              |            17.95 |             44.43 |
| spo2                   |            96.48 |             99.8  |
| temperature            |            36.76 |             32.33 |
| lactate                |             1.7  |              0.2  |
| creatinine             |             0.95 |             34.92 |
| hemoglobin             |             8.5  |             19.65 |
| bicarbonate            |            24.5  |             49    |

#### Patient 20375
| Feature                |   Original Value |   Generated Value |
|:-----------------------|-----------------:|------------------:|
| gender_F               |             0    |              0    |
| gender_M               |             1    |              1    |
| age                    |            58    |             58    |
| heart_rate             |           109.78 |            164.57 |
| mean_arterial_pressure |            81.25 |             42.7  |
| systolic_bp            |           124.04 |             59.67 |
| resp_rate              |            21.52 |             44.43 |
| spo2                   |            94.59 |             95.23 |
| temperature            |            36.63 |             31.2  |
| lactate                |             1.7  |              0.2  |
| creatinine             |             0.75 |             31.88 |
| hemoglobin             |            11.3  |             20    |
| bicarbonate            |            24    |             49    |

#### Patient 17892
| Feature                |   Original Value |   Generated Value |
|:-----------------------|-----------------:|------------------:|
| gender_F               |             1    |              1    |
| gender_M               |             0    |              0    |
| age                    |            56    |             56    |
| heart_rate             |            77.54 |            164.57 |
| mean_arterial_pressure |            92.98 |             92.87 |
| systolic_bp            |           124.19 |             59.67 |
| resp_rate              |            13.32 |             44.43 |
| spo2                   |            97.54 |            100    |
| temperature            |            36.86 |             39.95 |
| lactate                |             2.3  |              0.2  |
| creatinine             |             0.45 |             28.42 |
| hemoglobin             |            12    |             20    |
| bicarbonate            |            26.5  |             49    |


## CFVAE Comparison for y_vaso

Enhanced CFVAE (with Range + Disjointness losses) vs Baseline CFVAE (without them):

| target   |   patient_idx |   enhanced_validity |   baseline_validity |   enhanced_ovs |   baseline_ovs |   enhanced_l1 |   baseline_l1 |   enhanced_sparsity |   baseline_sparsity |
|:---------|--------------:|--------------------:|--------------------:|---------------:|---------------:|--------------:|--------------:|--------------------:|--------------------:|
| y_vaso   |         42956 |                   1 |                   1 |      0.024249  |       0.406618 |       2.3419  |       1.3919  |                  10 |                   9 |
| y_vaso   |         36320 |                   1 |                   1 |      0.0241822 |       0.408073 |       2.78818 |       1.26519 |                  10 |                   9 |
| y_vaso   |         16502 |                   1 |                   1 |      0.024198  |       0.405996 |       3.28551 |       1.62412 |                  10 |                  10 |
| y_vaso   |         61422 |                   1 |                   1 |      0.0242954 |       0.405724 |       2.64432 |       1.16067 |                  10 |                   9 |


## CFVAE Comparison for y_vent

Enhanced CFVAE (with Range + Disjointness losses) vs Baseline CFVAE (without them):

| target   |   patient_idx |   enhanced_validity |   baseline_validity |   enhanced_ovs |   baseline_ovs |   enhanced_l1 |   baseline_l1 |   enhanced_sparsity |   baseline_sparsity |
|:---------|--------------:|--------------------:|--------------------:|---------------:|---------------:|--------------:|--------------:|--------------------:|--------------------:|
| y_vent   |         39657 |                   0 |                   0 |      0.0205738 |       0.293096 |       2.20054 |      1.04488  |                   9 |                   9 |
| y_vent   |         20509 |                   0 |                   0 |      0.0209119 |       0.314324 |       3.12655 |      1.96111  |                   9 |                   9 |
| y_vent   |         20375 |                   0 |                   0 |      0.02053   |       0.281268 |       2.33045 |      0.984104 |                   9 |                   9 |
| y_vent   |         17892 |                   0 |                   0 |      0.0208764 |       0.309858 |       2.69882 |      1.56125  |                   9 |                   9 |

