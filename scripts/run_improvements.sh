#!/usr/bin/env bash
# run_improvements.sh — Publication-quality improvement pipeline.
#
# Fixes applied vs. initial pipeline:
#   1. True 3-seed training (seeds 42, 123, 456) for CodeT5 + DistilBERT
#      → replaces std=0.0 with honest mean ± std across independent training runs
#   2. CodeBERT supervised baseline (alpha=1.0, no KD)
#      → provides direct fine-tuning comparison for the baselines table
#   3. Focal loss retraining (gamma=2) for CodeT5
#      → targets TimestampDependence (F1=0.53) and Reentrancy (F1=0.68)
#   4. High-res IG (200 steps, 10 showcase contracts)
#      → publication-quality attribution figures
#   5. Re-run benchmark with all new models
#   6. Regenerate paper figures
#
# Expected total GPU time: ~80-90 h on RTX 3050 6 GB.
# Run as: nohup bash scripts/run_improvements.sh 2>&1 | tee logs/improvements.log &

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

VENV="$ROOT/venv/bin/python"
py() { "$VENV" "$@"; }
LOG="$ROOT/logs"
mkdir -p "$LOG" results

log()  { echo "[$(date '+%H:%M:%S')] $*"; }
skip() { log "SKIP (already exists): $1"; }

# ─────────────────────────────────────────────────────────────────────────────
# Helper: train one student variant if the output dir doesn't yet have a model
# Usage: maybe_train <out_dir> <label> -- <distill args...>
# ─────────────────────────────────────────────────────────────────────────────
maybe_train() {
    local out_dir="$1"; local label="$2"; shift 2
    # skip the "--" separator
    if [[ "$1" == "--" ]]; then shift; fi
    if [ -f "$out_dir/config.json" ]; then
        skip "$label ($out_dir)"
    else
        log "Training $label ..."
        py train/distill_student.py "$@" \
            2>&1 | tee "$LOG/${label}.log"
        log "$label done."
    fi
}

# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — 3-seed CodeT5-small training
# ─────────────────────────────────────────────────────────────────────────────
log "=== Phase 1: 3-seed CodeT5-small ==="
for SEED in 42 123 456; do
    maybe_train "models/student/codet5_s${SEED}" "codet5_s${SEED}" \
        --config  train/config.yaml \
        --student codet5 \
        --logits  teacher_logits/train_logits.pt \
        --seed    "$SEED"
done

# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 — 3-seed DistilBERT training
# ─────────────────────────────────────────────────────────────────────────────
log "=== Phase 2: 3-seed DistilBERT ==="
for SEED in 42 123 456; do
    maybe_train "models/student/distilbert_s${SEED}" "distilbert_s${SEED}" \
        --config  train/config.yaml \
        --student distilbert \
        --logits  teacher_logits/train_logits.pt \
        --seed    "$SEED"
done

# ─────────────────────────────────────────────────────────────────────────────
# Phase 3a — CodeBERT supervised baseline (no KD, alpha=1.0)
# ─────────────────────────────────────────────────────────────────────────────
log "=== Phase 3a: CodeBERT supervised baseline ==="
maybe_train "models/student/codebert_supervised" "codebert_supervised" \
    --config  train/config.yaml \
    --student codebert \
    --logits  teacher_logits/train_logits.pt \
    --alpha   1.0

# ─────────────────────────────────────────────────────────────────────────────
# Phase 3b — CodeT5 hard-labels only (alpha=1.0, no KD)
#   → ablates KD contribution for the primary model; resolves reviewer L1
# ─────────────────────────────────────────────────────────────────────────────
log "=== Phase 3b: CodeT5 supervised (alpha=1.0, no KD) ==="
maybe_train "models/student/codet5_supervised" "codet5_supervised" \
    --config  train/config.yaml \
    --student codet5 \
    --logits  teacher_logits/train_logits.pt \
    --alpha   1.0

# ─────────────────────────────────────────────────────────────────────────────
# Phase 4 — CodeT5 with focal loss (gamma=2, seed=42)
# ─────────────────────────────────────────────────────────────────────────────
log "=== Phase 4: CodeT5 focal loss (gamma=2) ==="
maybe_train "models/student/codet5_focal2" "codet5_focal2" \
    --config       train/config.yaml \
    --student      codet5 \
    --logits       teacher_logits/train_logits.pt \
    --focal_gamma  2.0

# ─────────────────────────────────────────────────────────────────────────────
# Phase 5 — High-res IG (200 steps, 10 showcase contracts)
# ─────────────────────────────────────────────────────────────────────────────
log "=== Phase 5: High-res IG (200 steps) ==="
if [ -f "results/ig_highres_summary.json" ]; then
    skip "ig_highres"
else
    py explain/ig_highres.py \
        --config  train/config.yaml \
        --model   models/student/codet5 \
        --n_steps 200 \
        2>&1 | tee "$LOG/ig_highres.log"
    log "High-res IG done."
fi

# ─────────────────────────────────────────────────────────────────────────────
# Phase 6 — Re-run full benchmark with all new models
# ─────────────────────────────────────────────────────────────────────────────
log "=== Phase 6: Benchmark (all models) ==="
py eval/benchmark.py \
    --config     train/config.yaml \
    --output     results/benchmark_table_v2.csv \
    --skip_teacher \
    2>&1 | tee "$LOG/benchmark_v2.log"
# Save v2 as canonical
cp results/benchmark_full.json results/benchmark_full_v2.json

# ─────────────────────────────────────────────────────────────────────────────
# Phase 6b — Bootstrap CIs (L2: proper confidence intervals)
# ─────────────────────────────────────────────────────────────────────────────
log "=== Phase 6b: Bootstrap CIs (1000 iterations) ==="
if [ -f "results/bootstrap_ci.json" ]; then
    skip "bootstrap_ci"
else
    py eval/bootstrap_ci.py \
        --config   train/config.yaml \
        --preds_dir results/predictions \
        --n_boot   1000 \
        2>&1 | tee "$LOG/bootstrap_ci.log"
    log "Bootstrap CIs done."
fi

# ─────────────────────────────────────────────────────────────────────────────
# Phase 6c — PureChain vs Sepolia comparison
# ─────────────────────────────────────────────────────────────────────────────
log "=== Phase 6c: PureChain vs Sepolia comparison ==="
if [ -f "results/chain_comparison.json" ]; then
    skip "chain_comparison"
else
    py eval/chain_comparison.py \
        --config train/config.yaml \
        2>&1 | tee "$LOG/chain_comparison.log"
    log "Chain comparison done."
fi

# ─────────────────────────────────────────────────────────────────────────────
# Phase 7 — Regenerate figures with v2 results
# ─────────────────────────────────────────────────────────────────────────────
log "=== Phase 7: Regenerate figures ==="
py scripts/generate_figures.py \
    2>&1 | tee "$LOG/figures_v2.log"

# ─────────────────────────────────────────────────────────────────────────────
log "======================================================"
log " Improvements COMPLETE."
log "======================================================"
log "  New benchmark  : results/benchmark_full_v2.json"
log "  3-seed models  : models/student/codet5_s{42,123,456}/"
log "  CodeBERT base  : models/student/codebert_supervised/"
log "  CodeT5 no-KD   : models/student/codet5_supervised/"
log "  Focal model    : models/student/codet5_focal2/"
log "  IG highres     : results/ig_highres/"
log "  Bootstrap CIs  : results/bootstrap_ci.json"
log "  Chain compare  : results/chain_comparison.json"
log "  Figures        : results/fig_*.png"
