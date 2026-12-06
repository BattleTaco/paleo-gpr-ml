#!/usr/bin/env bash
# Amendment A10 (experiment_03): RT-DETR-l, the second detector family, on A9 folds. Resumable.
# Waits for A9 to finish so the two don't share the GPU.
# Usage (repo root): bash scripts/a10_rtdetr.sh [python]
set -euo pipefail
PY="${1:-../paleo-gpr-ml/.venv/Scripts/python.exe}"
RAW=data/processed/synthetic/a1_full
IMG=data/processed/synthetic/a1_full_images
FOLDS=results/tables/a1_full_folds_geom.csv
LOG=$RAW/a10_rtdetr.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

until grep -q "A9 done" "$RAW/a9_geometry_folds.log" 2>/dev/null; do sleep 60; done
log "A10 step 1: train RT-DETR-l, void and rm020, geometry folds"
"$PY" -m src.models.run_transfer_cv --images "$IMG" --manifest "$RAW/manifest.csv" \
  --folds "$FOLDS" --conditions void rm020 --model rtdetr-l.pt --suffix _a10 >> "$LOG" 2>&1
log "A10 step 2: analysis (geometry clusters)"
"$PY" -m src.models.analyze_transfer --suffix _a10 --cluster geometry >> "$LOG" 2>&1
"$PY" -m src.models.box_placement --cond void_a10 >> "$LOG" 2>&1
log "A10 done"
