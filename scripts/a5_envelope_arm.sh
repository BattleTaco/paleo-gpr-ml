#!/usr/bin/env bash
# Amendment A5 (experiment_03): sign-free envelope input arm on the full A1 set.
# Resumable: finished CV runs are skipped. Usage (repo root): bash scripts/a5_envelope_arm.sh [python]
set -euo pipefail
PY="${1:-../paleo-gpr-ml/.venv/Scripts/python.exe}"
RAW=data/processed/synthetic/a1_full
IMG=data/processed/synthetic/a1_full_images_env
LOG=$RAW/a5_envelope.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

log "A5 step 1: envelope images"
"$PY" -m src.data.process_gprmax_output --manifest "$RAW/manifest.csv" --raw-dir "$RAW" \
  --out-dir "$IMG" --representation envelope >> "$LOG" 2>&1
log "A5 step 2: CV training (void, rm020 on envelopes)"
"$PY" -m src.models.run_transfer_cv --images "$IMG" --manifest "$RAW/manifest.csv" \
  --conditions void rm020 --suffix _env >> "$LOG" 2>&1
log "A5 step 3: analysis"
"$PY" -m src.models.analyze_transfer --suffix _env >> "$LOG" 2>&1
"$PY" -m src.models.box_placement --cond void_env >> "$LOG" 2>&1
for t in iou05 hit; do
  "$PY" -m src.visualization.plot_sign_vs_r --metric "results/tables/transfer_curve_${t}_env.csv" \
    --ylabel "AP ($t), void-trained, envelope input" --out "results/figures/transfer_vs_r_${t}_env.png" >> "$LOG" 2>&1
done
log "A5 done"
