# Results (gt)

## Segmentation / vCDR error

| group | n | Dice disc | Dice cup | vCDR MAE (vs exp1) | exp1 vs exp2 MAE |
|---|---|---|---|---|---|
| papila_val | 72 | – | – | – | 0.035 |
| papila_test | 72 | – | – | – | 0.040 |
| external_all | 485 | – | – | – | – |
| external_HUC | 311 | – | – | – | – |
| external_HUMS+HCSC | 174 | – | – | – | – |

## Baseline: screen = vCDR ≥ t (t = 0.422 from validation; reference 0.65)

| group | n (glaucoma) | AUC | 95% CI | sens@t | spec@t | sens@0.65 | spec@0.65 |
|---|---|---|---|---|---|---|---|
| papila_val | 62 (14) | 0.793 | [0.606, 0.950] | 0.71 | 0.88 | 0.21 | 1.00 |
| papila_test | 62 (12) | 0.688 | [0.458, 0.892] | 0.58 | 0.82 | 0.17 | 1.00 |
| external_all | 485 (172) | 0.964 | [0.948, 0.978] | 0.98 | 0.62 | 0.66 | 0.98 |
| external_HUC | 311 (116) | 0.980 | [0.966, 0.991] | 0.98 | 0.67 | 0.70 | 1.00 |
| external_HUMS+HCSC | 174 (56) | 0.927 | [0.888, 0.962] | 0.98 | 0.53 | 0.59 | 0.96 |

![plots](plots_gt.png)
