#!/usr/bin/env bash
# Full pipeline. Usage: bash scripts/run_all.sh [configs/gpu.yaml]
set -euo pipefail
export GCDR_CONFIG=${1:-configs/default.yaml}
python -m src.prep.download
python -m src.prep.parse_datasets
python -m src.prep.split
python -m pytest -q tests
python -m src.analyze --gt-only          # what the expert vCDR alone achieves
python -m src.prep.localize train        # step 2a: coarse disc localiser
python -m src.prep.localize crops        # step 2b: square crops
python -m src.train_seg                  # step 3
python -m src.evaluate                   # steps 4 + 6: per-image predictions
python -m src.analyze                    # steps 5 + 6: baseline, classifier, AUC
