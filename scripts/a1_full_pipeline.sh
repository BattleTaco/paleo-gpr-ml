#!/usr/bin/env bash
# Full A1 pipeline after the 800 B-scans are simulated (note 15, experiment_03 A1 to A4).
#
#   1. wait until every model in the manifest is merged
#   2. fidelity gate on the full set; stop here unless gate.pass is true
#   3. images + labels, label-box audit, Cbase
#   4. grouped 5-fold CV training: 3 conditions x 5 folds x 5 seeds (GPU)
#   5. H1 analysis at IoU 0.5, IoU 0.3 and column hit; figures
#
# Every step is resumable: finished B-scans, references, CV runs and images are skipped.
# Usage (from the repo root): bash scripts/a1_full_pipeline.sh [python]
set -euo pipefail

PY="${1:-../paleo-gpr-ml/.venv/Scripts/python.exe}"
RAW=data/processed/synthetic/a1_full
IMG=data/processed/synthetic/a1_full_images
LOG=$RAW/pipeline.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

total=$(($(wc -l < "$RAW/manifest.csv") - 1))
while true; do
  done_n=$(ls "$RAW" | grep -c '_merged\.h5$' || true)
  [ "$done_n" -ge "$total" ] && break
  log "waiting for simulations: $done_n / $total merged"
  sleep 300
done
log "all $total B-scans merged"

log "step 2: fidelity gate"
"$PY" -m src.data.check_gprmax_fidelity --raw-dir "$RAW" --config configs/synthetic_a1_full.yaml --tag a1_full >> "$LOG" 2>&1
gate=$("$PY" -c "import json;print(json.load(open('results/tables/gprmax_fidelity_summary_a1_full.json'))['gate']['pass'])")
log "gate pass: $gate"
if [ "$gate" != "True" ]; then
  log "gate did not pass: stopping before any training"
  exit 2
fi

log "step 3: images, label audit, Cbase"
"$PY" -m src.data.process_gprmax_output --manifest "$RAW/manifest.csv" --raw-dir "$RAW" --out-dir "$IMG" >> "$LOG" 2>&1
"$PY" -m src.data.audit_label_boxes --raw-dir "$RAW" --tag a1_full >> "$LOG" 2>&1
"$PY" -m src.models.run_cbase_sweep --raw-dir "$RAW" --images "$IMG" >> "$LOG" 2>&1

log "step 4: CV training"
"$PY" -m src.models.run_transfer_cv --images "$IMG" --manifest "$RAW/manifest.csv" >> "$LOG" 2>&1

log "step 5: analysis and figures"
"$PY" -m src.models.analyze_transfer >> "$LOG" 2>&1
"$PY" -m src.models.analyze_cbase >> "$LOG" 2>&1
"$PY" -m src.visualization.plot_sign_vs_r --physics results/tables/gprmax_fidelity_sweep.csv \
  --out results/figures/sign_vs_r_physics_a1_full.png >> "$LOG" 2>&1
for t in iou05 hit; do
  "$PY" -m src.visualization.plot_sign_vs_r --metric "results/tables/transfer_curve_$t.csv" \
    --ylabel "AP ($t), void-trained" --out "results/figures/transfer_vs_r_$t.png" >> "$LOG" 2>&1
  "$PY" -m src.visualization.plot_sign_vs_r --metric "results/tables/cbase_curve_${t}_blind.csv" \
    --ylabel "AP ($t), Cbase blind" --out "results/figures/cbase_vs_r_${t}_blind.png" >> "$LOG" 2>&1
  "$PY" -m src.visualization.plot_sign_vs_r --metric "results/tables/cbase_curve_${t}_void.csv" \
    --ylabel "AP ($t), Cbase void-gated" --out "results/figures/cbase_vs_r_${t}_void.png" >> "$LOG" 2>&1
done
log "pipeline done"
