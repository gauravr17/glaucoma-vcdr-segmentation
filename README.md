# Glaucoma Detection from Fundus Photos (vCDR + U-Net)

Segments the **optic disc** and **optic cup** in retinal fundus photographs, computes the **vertical cup-to-disc ratio (vCDR)** from ellipse fits, and evaluates glaucoma screening with patient-level splits and external-clinic testing.

> **Medical Disclaimer:** This repository is for research and educational purposes only. It is **not** a medical device or clinical diagnostic tool and must not be used for patient care.

## Pipeline Overview

1. **Datasets & parsing (`src/prep/download.py`, `src/prep/parse_datasets.py`)**
   - **PAPILA** (488 eyes, 244 patients, 2 ophthalmologist contours + clinical labels) — primary train / val / test.
   - **RIM-ONE DL** (485 eyes across HUC and HUMS+HCSC hospitals) — external test set.
   - Optional **REFUGE** support: drop REFUGE images/masks (`0 = cup`, `128 = rim`, `255 = bg`) under `data/raw/refuge/` and re-run `parse_datasets.py`.
2. **Patient-level split (`src/prep/split.py`)**
   - Stratified by each patient's worst diagnosis (`70/15/15`), keeping both eyes (`OD`/`OS`) of every patient in the same split.
   - PAPILA `"suspect"` cases (diagnosis `2`) are excluded from binary AUC and reported separately.
3. **Disc localisation & square crop (`src/prep/localize.py`)**
   - Coarse ResNet18 U-Net on downscaled full images (with brightest-blob fallback) produces a square crop around the disc (`pad=0.6`).
4. **Disc & cup U-Net (`src/train_seg.py`)**
   - `smp.Unet("resnet34", encoder_weights="imagenet", classes=2)` trained with `BCE + Dice` loss, geometric + colour/gamma augmentations, and early stopping on validation cup Dice.
5. **Masks → vCDR, baseline & optional classifier (`src/cdr.py`, `src/evaluate.py`, `src/analyze.py`)**
   - Fits an ellipse (`cv2.fitEllipse`) to each post-processed mask and computes `vCDR = cup_height / disc_height` (with raw pixel-extent height as cross-check).
   - Evaluates `screen = vCDR >= t` with `t` selected on the validation split via Youden's J (plus `0.65` as reference).
   - Trains an L2-regularised logistic regression on scale-free shape features (`vcdr`, `hcdr`, `acdr`, ISNT rim ratios) and only adopts it if it beats the vCDR baseline AUC on validation.
6. **Single-image CLI (`src/predict.py`)**
   - `python -m src.predict path/to/fundus.jpg` outputs vCDR, screening flag, and an overlay PNG.

## Trained Model Results (ResNet34 U-Net, 512×512 crops)

Trained on PAPILA (patient-level split) and evaluated on held-out PAPILA test and external RIM-ONE DL (zero fine-tuning). Full report in [`reports/summary_model.md`](reports/summary_model.md) and [`reports/plots_model.png`](reports/plots_model.png).

- **Disc localisation (PAPILA test):** 100% of discs fully contained (`min = 1.0`, `0` fallbacks).
- **Segmentation & vCDR error:**

| Group | n | Dice disc | Dice cup | vCDR MAE (vs exp1) | exp1 vs exp2 MAE |
|---|---:|---:|---:|---:|---:|
| `papila_val` | 72 | 0.968 | 0.770 | 0.049 | 0.035 |
| `papila_test` | 72 | 0.962 | 0.762 | 0.057 | 0.040 |
| `external_all` (RIM-ONE DL) | 485 | 0.925 | 0.764 | 0.069 | – |
| `external_HUC` | 311 | 0.927 | 0.747 | 0.071 | – |
| `external_HUMS+HCSC` | 174 | 0.921 | 0.794 | 0.063 | – |

- **Screening AUC (suspects excluded; `t = 0.484` chosen on validation):**
  - **vCDR baseline:** PAPILA test **0.692** (oracle expert vCDR: 0.688), RIM-ONE DL external **0.939** (HUC **0.965**, HUMS+HCSC **0.890**; sens 0.91 / spec 0.82 at `t`).
  - **Shape-feature classifier** (`vcdr`, `hcdr`, `acdr`, ISNT rim ratios): beat baseline on validation (**0.796** vs **0.754**) → **adopted**; PAPILA test **0.715** (sens 0.58 / spec 0.94), RIM-ONE DL external **0.943** (HUMS+HCSC **0.913**).

### Evaluation Plots

![ROC curves, vCDR scatter, and diagnosis boxplots](reports/plots_model.png)

### Segmentation Overlays
*Green = predicted disc, Blue = predicted cup, White = ophthalmologist ground truth.*

| PAPILA Test (Best — Cup Dice 0.95) | PAPILA Test (Median — Cup Dice 0.81) | External RIM-ONE DL (Median — Cup Dice 0.81) |
|---|---|---|
| ![PAPILA best](reports/overlays/test_best_RET241OD_cupdice0.95_vcdr0.37_gt0.37.png) | ![PAPILA median](reports/overlays/test_median_RET266OS_cupdice0.81_vcdr0.27_gt0.29.png) | ![RIM-ONE median](reports/overlays/external_median_rimone_r2_Im200_cupdice0.81_vcdr0.27_gt0.29.png) |

## Expert-Mask Baseline (Oracle)

Before training any model, `python -m src.analyze --gt-only` measures the inter-expert vCDR disagreement floor and the oracle AUC achievable from expert contours alone:

| Group | n (glaucoma) | exp1 vs exp2 vCDR MAE | Oracle vCDR AUC (95% CI) | Sens @ t=0.422 | Spec @ t=0.422 |
|---|---:|---:|---:|---:|---:|
| `papila_val` | 62 (14) | 0.035 | 0.793 [0.606, 0.950] | 0.71 | 0.88 |
| `papila_test` | 62 (12) | 0.040 | 0.688 [0.458, 0.892] | 0.58 | 0.82 |
| `external_all` (RIM-ONE DL) | 485 (172) | – | 0.964 [0.948, 0.978] | 0.98 | 0.62 |
| `external_HUC` | 311 (116) | – | 0.980 [0.966, 0.991] | 0.98 | 0.67 |
| `external_HUMS+HCSC` | 174 (56) | – | 0.927 [0.888, 0.962] | 0.98 | 0.53 |

## Running Training on GPU (Colab / Kaggle)

On this Windows machine, Windows Application Control blocks PyTorch's native `_C` DLL (and there is no NVIDIA GPU). To train the U-Net models on a free GPU:

1. Open `notebooks/colab_train.ipynb` in Google Colab (or Kaggle) and select a **GPU** runtime.
2. Upload `glaucoma-cdr-code.zip` when prompted (already packaged in the project root, or regenerate it without `data/`, `models/`, `.venv/`).
3. Run all cells — it downloads PAPILA and RIM-ONE DL, runs tests, trains the localiser + ResNet34 U-Net (`configs/gpu.yaml`), evaluates internal + external sets, and exports `results.zip` containing `models/` and `reports/`.

## Running Locally (Linux / macOS / Unrestricted Windows)

```bash
pip install -r requirements.txt
bash scripts/run_all.sh configs/default.yaml   # or configs/gpu.yaml on GPU
```

Run unit tests:
```bash
pytest -q tests
```
