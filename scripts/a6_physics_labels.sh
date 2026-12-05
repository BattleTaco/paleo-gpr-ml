#!/usr/bin/env bash
# Amendment A6 (experiment_03): target-velocity label boxes. Resumable.
# Usage (repo root): bash scripts/a6_physics_labels.sh [python]
set -euo pipefail
PY="${1:-../paleo-gpr-ml/.venv/Scripts/python.exe}"
RAW=data/processed/synthetic/a1_full
IMG=data/processed/synthetic/a1_full_images_a6
LOG=$RAW/a6_physics_labels.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

log "A6 step 1: label audit with physics boxes (gate: r < 0 in-box energy must rise)"
"$PY" -m src.data.audit_label_boxes --raw-dir "$RAW" --tag a1_full_a6 --labels physics >> "$LOG" 2>&1
log "A6 step 2: images + physics labels"
"$PY" -m src.data.process_gprmax_output --manifest "$RAW/manifest.csv" --raw-dir "$RAW" \
  --out-dir "$IMG" --labels physics >> "$LOG" 2>&1
log "A6 step 3: re-score the existing 75 detectors on physics boxes"
"$PY" -m src.models.rescore_labels --labels-dir "$IMG" >> "$LOG" 2>&1
"$PY" -m src.models.analyze_transfer --suffix _a6gt >> "$LOG" 2>&1
log "A6 step 4: retrain void and rm020 on physics labels"
"$PY" -m src.models.run_transfer_cv --images "$IMG" --manifest "$RAW/manifest.csv" \
  --conditions void rm020 --suffix _a6 >> "$LOG" 2>&1
log "A6 step 5: analysis"
"$PY" -m src.models.analyze_transfer --suffix _a6 >> "$LOG" 2>&1
"$PY" -m src.models.box_placement --cond void_a6 >> "$LOG" 2>&1
log "A6 done"
