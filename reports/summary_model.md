# Results (model)

## Segmentation / vCDR error

| group | n | Dice disc | Dice cup | vCDR MAE (vs exp1) | exp1 vs exp2 MAE |
|---|---|---|---|---|---|
| papila_val | 72 | 0.968 | 0.770 | 0.049 | 0.035 |
| papila_test | 72 | 0.962 | 0.762 | 0.057 | 0.040 |
| external_all | 485 | 0.925 | 0.764 | 0.069 | – |
| external_HUC | 311 | 0.927 | 0.747 | 0.071 | – |
| external_HUMS+HCSC | 174 | 0.921 | 0.794 | 0.063 | – |

## Baseline: screen = vCDR ≥ t (t = 0.484 from validation; reference 0.65)

| group | n (glaucoma) | AUC | 95% CI | sens@t | spec@t | sens@0.65 | spec@0.65 |
|---|---|---|---|---|---|---|---|
| papila_val | 62 (14) | 0.754 | [0.549, 0.930] | 0.57 | 1.00 | 0.14 | 1.00 |
| papila_test | 62 (12) | 0.692 | [0.465, 0.903] | 0.42 | 1.00 | 0.00 | 1.00 |
| external_all | 485 (172) | 0.939 | [0.915, 0.958] | 0.91 | 0.82 | 0.37 | 0.99 |
| external_HUC | 311 (116) | 0.965 | [0.940, 0.985] | 0.95 | 0.88 | 0.36 | 1.00 |
| external_HUMS+HCSC | 174 (56) | 0.890 | [0.838, 0.936] | 0.82 | 0.74 | 0.39 | 0.97 |

Oracle (expert vCDR as the score): papila_val AUC 0.793, papila_test AUC 0.688, external_all AUC 0.964, external_HUC AUC 0.980, external_HUMS+HCSC AUC 0.927

## Classifier on shape features

Validation AUC 0.796 vs baseline 0.754 → **adopted**

| group | AUC | 95% CI | sens@t | spec@t |
|---|---|---|---|---|
| papila_val | 0.796 | [0.595, 0.962] | 0.71 | 0.98 |
| papila_test | 0.715 | [0.505, 0.910] | 0.58 | 0.94 |
| external_all | 0.943 | [0.919, 0.962] | 0.95 | 0.75 |
| external_HUC | 0.961 | [0.936, 0.981] | 0.96 | 0.79 |
| external_HUMS+HCSC | 0.913 | [0.865, 0.957] | 0.93 | 0.68 |

![plots](plots_model.png)
