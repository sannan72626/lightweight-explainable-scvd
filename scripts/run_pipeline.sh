#!/usr/bin/env bash
# run_pipeline.sh — Full end-to-end training + evaluation pipeline.
#
# Run AFTER teacher fine-tuning completes (teacher already running):
#   bash scripts/run_pipeline.sh 2>&1 | tee logs/pipeline.log
#
# The script waits for models/teacher/ to be populated before proceeding.
# It is safe to run while finetune_teacher_qlora.py is still training.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

VENV="$ROOT/venv/bin/python"
# Alias to avoid quoting pyeverywhere (path contains spaces)
py() { "$VENV" "$@"; }
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR" results

log() { echo "[$(date '+%H:%M:%S')] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

# ── Phase 1: wait for teacher ──────────────────────────────────────────────────
log "Waiting for teacher checkpoint (models/teacher/adapter_config.json or config.json) ..."
while true; do
    if [ -f "models/teacher/adapter_config.json" ] || [ -f "models/teacher/config.json" ]; then
        log "Teacher checkpoint found."
        break
    fi
    sleep 60
done

# ── Phase 2: save teacher logits ──────────────────────────────────────────────
if [ -f "teacher_logits/train_logits.pt" ]; then
    log "Teacher logits already exist — skipping save_teacher_logits."
else
    log "Saving teacher logits for offline KD ..."
    py train/save_teacher_logits.py \
        --config      train/config.yaml \
        --teacher_dir models/teacher \
        --output      teacher_logits/train_logits.pt \
        --batch_size  2 \
        2>&1 | tee "$LOG_DIR/save_logits.log"
    log "Logits saved."
fi

# ── Phase 3: distill CodeT5-small (default T=4) ───────────────────────────────
if [ -f "models/student/codet5/config.json" ]; then
    log "CodeT5-small model already exists — skipping distillation."
else
    log "Distilling CodeT5-small student (T=4) ..."
    py train/distill_student.py \
        --config  train/config.yaml \
        --student codet5 \
        --logits  teacher_logits/train_logits.pt \
        2>&1 | tee "$LOG_DIR/distill_codet5.log"
    log "CodeT5-small distillation done."
fi

# ── Phase 4: distill DistilBERT ───────────────────────────────────────────────
if [ -f "models/student/distilbert/config.json" ]; then
    log "DistilBERT model already exists — skipping distillation."
else
    log "Distilling DistilBERT student ..."
    py train/distill_student.py \
        --config  train/config.yaml \
        --student distilbert \
        --logits  teacher_logits/train_logits.pt \
        2>&1 | tee "$LOG_DIR/distill_distilbert.log"
    log "DistilBERT distillation done."
fi

# ── Phase 5: KD temperature ablation (T=2, T=6; T=4 already done) ────────────
log "Training KD temperature ablation variants ..."
for TEMP in 2 6; do
    if [ -f "models/student/codet5_T${TEMP}/config.json" ]; then
        log "  CodeT5-small T=${TEMP} already exists — skipping."
    else
        log "  CodeT5-small at T=$TEMP ..."
        py train/distill_student.py \
            --config  train/config.yaml \
            --student codet5 \
            --logits  teacher_logits/train_logits.pt \
            --temp    "$TEMP" \
            2>&1 | tee "$LOG_DIR/distill_codet5_T${TEMP}.log"
        log "  T=$TEMP done."
    fi
done

# ── Phase 6: explainability ───────────────────────────────────────────────────
log "Computing attention heatmaps ..."
py explain/attention_viz.py \
    --config    train/config.yaml \
    --model     models/student/codet5 \
    --data      data/splits/test \
    --n_samples 100 \
    2>&1 | tee "$LOG_DIR/attention.log"

log "Computing Integrated Gradients ..."
py explain/integrated_gradients.py \
    --config    train/config.yaml \
    --model     models/student/codet5 \
    --data      data/splits/test \
    --n_samples 100 \
    --n_steps   100 \
    --baseline  zero \
    2>&1 | tee "$LOG_DIR/ig.log"

log "Computing Spearman correlation (attention vs IG) ..."
py explain/correlation.py \
    --attn_summary results/attention_summary.json \
    --ig_dir       results/ig_attributions \
    --output       results/correlation_report.json \
    2>&1 | tee "$LOG_DIR/correlation.log"

# ── Phase 7: benchmark ────────────────────────────────────────────────────────
log "Running benchmark evaluation (3 seeds) ..."
py eval/benchmark.py \
    --config  train/config.yaml \
    --output  results/benchmark_table.csv \
    --skip_teacher \
    2>&1 | tee "$LOG_DIR/benchmark.log"

# ── Phase 8: ablation studies ─────────────────────────────────────────────────
log "Running ablation studies ..."
py eval/ablation.py --config train/config.yaml --type attribution
py eval/ablation.py --config train/config.yaml --type model_size
py eval/ablation.py --config train/config.yaml --type kd_temperature
py eval/ablation.py --config train/config.yaml --type cross_chain

# ── Phase 9: figures ──────────────────────────────────────────────────────────
log "Generating paper figures ..."
py scripts/generate_figures.py \
    2>&1 | tee "$LOG_DIR/figures.log"

# ── Phase 10: deploy VulnerabilityLogger to PureChain ─────────────────────────
log "Deploying VulnerabilityLogger.sol to PureChain ..."
py deploy/deploy_logger.py \
    2>&1 | tee "$LOG_DIR/deploy.log"
log "Contract deployed."

# ── Phase 11: PureChain performance suite ─────────────────────────────────────
log "Running PureChain performance benchmarks (~5 min) ..."
py eval/purechain_perf.py \
    2>&1 | tee "$LOG_DIR/purechain_perf.log"
log "PureChain benchmarks done."

# ── Phase 12: regenerate figures (now with PureChain TPS data) ────────────────
log "Regenerating figures with PureChain data ..."
py scripts/generate_figures.py \
    2>&1 | tee "$LOG_DIR/figures_final.log"

# ── Done ──────────────────────────────────────────────────────────────────────
log "======================================================"
log " Pipeline COMPLETE. All results in results/"
log "======================================================"
log "  Benchmark    : results/benchmark_table.csv"
log "  Full metrics : results/benchmark_full.json"
log "  Ablations    : results/ablation_results.json"
log "  Correlation  : results/correlation_report.json"
log "  PureChain    : results/purechain_performance.json"
log "  Contract     : results/contract_address.txt"
log "  Figures      : results/fig_*.png"
