#!/usr/bin/env bash
# Amendment A9 (experiment_03): geometry-grouped folds, a leak check. Resumable.
# Usage (repo root): bash scripts/a9_geometry_folds.sh [python]
set -euo pipefail
PY="${1:-../paleo-gpr-ml/.venv/Scripts/python.exe}"
RAW=data/processed/synthetic/a1_full
IMG=data/processed/synthetic/a1_full_images
FOLDS=results/tables/a1_full_folds_geom.csv
LOG=$RAW/a9_geometry_folds.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

log "A9 step 1: main A2 predictions re-bootstrapped on 16 geometry clusters"
"$PY" -m src.models.analyze_transfer --cluster geometry >> "$LOG" 2>&1
log "A9 step 2: retrain void, rm020, void_flip on geometry folds"
"$PY" -m src.models.run_transfer_cv --images "$IMG" --manifest "$RAW/manifest.csv" \
  --folds "$FOLDS" --conditions void rm020 void_flip --suffix _a9 >> "$LOG" 2>&1
log "A9 step 3: analysis (geometry clusters)"
"$PY" -m src.models.analyze_transfer --suffix _a9 --cluster geometry >> "$LOG" 2>&1
"$PY" -m src.models.box_placement --cond void_a9 >> "$LOG" 2>&1
log "A9 done"
