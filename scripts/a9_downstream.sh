#!/usr/bin/env bash
# A9 follow-through (experiment_03): A9 replaced A2, so the A5 envelope arm, the A6 physics-label
# arm and the occlusion test are recomputed on geometry-grouped folds. Resumable.
# Usage (repo root): bash scripts/a9_downstream.sh [python]
set -euo pipefail
PY="${1:-../paleo-gpr-ml/.venv/Scripts/python.exe}"
RAW=data/processed/synthetic/a1_full
FOLDS=results/tables/a1_full_folds_geom.csv
LOG=$RAW/a9_downstream.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

log "step 1: A5 envelope arm on geometry folds"
"$PY" -m src.models.run_transfer_cv --images data/processed/synthetic/a1_full_images_env \
  --manifest "$RAW/manifest.csv" --folds "$FOLDS" --conditions void rm020 --suffix _a9env >> "$LOG" 2>&1
"$PY" -m src.models.analyze_transfer --suffix _a9env --cluster geometry >> "$LOG" 2>&1
"$PY" -m src.models.box_placement --cond void_a9env >> "$LOG" 2>&1
log "step 2: A6 physics-label arm on geometry folds"
"$PY" -m src.models.run_transfer_cv --images data/processed/synthetic/a1_full_images_a6 \
  --manifest "$RAW/manifest.csv" --folds "$FOLDS" --conditions void rm020 --suffix _a9a6 >> "$LOG" 2>&1
"$PY" -m src.models.analyze_transfer --suffix _a9a6 --cluster geometry >> "$LOG" 2>&1
"$PY" -m src.models.box_placement --cond void_a9a6 >> "$LOG" 2>&1
log "step 3: occlusion test on the A9 void detectors"
"$PY" -m src.models.occlusion_test --folds "$FOLDS" --cond void_a9 >> "$LOG" 2>&1
log "A9 downstream done"
