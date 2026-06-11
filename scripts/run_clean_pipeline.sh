#!/usr/bin/env bash
# run_clean_pipeline.sh — full pipeline on the CLEAN (near-dedup) splits.
#
# Clean-split fixes baked in:
#   - data/splits_clean: MinHash near-dedup (J>0.8), 0 train/test leakage
#   - source_dataset + label_quality provenance tags on every contract
#   - teacher RETRAINED on clean train (no leakage path through soft labels)
#   - 3-seed for ALL student variants incl. focal & no-KD (was single-seed)
#
# Phases:
#   0a teacher QLoRA retrain        0b teacher logits over clean train
#   1  3-seed CodeT5+KD             2  3-seed DistilBERT
#   3a CodeBERT supervised          3b 3-seed CodeT5 no-KD (alpha=1)
#   4  3-seed CodeT5 focal (g=2)    5  high-res IG
#   6  benchmark + Slither + bootstrap CIs   6c chain comparison   7 figures
#
# Run: nohup bash scripts/run_clean_pipeline.sh >> logs/clean_pipeline.log 2>&1 &

set -euo pipefail
# NOTE: expandable_segments:True helps the 7B teacher eval avoid OOM, but it
# triggers "CUDA driver error: out of memory" in the T5 student attention on
# WSL2 GPU-PV. So it is applied ONLY to the teacher phase (inline), never globally.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"; cd "$ROOT"
VENV="$ROOT/venv/bin/python"; py() { "$VENV" "$@"; }
LOG="$ROOT/logs"; mkdir -p "$LOG" results
log()  { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
skip() { log "SKIP (exists): $1"; }

# Wait until the GPU has enough free VRAM before starting a phase, so memory
# from the previous (e.g. 7B teacher) subprocess has fully released. Prevents
# transition-OOM on the shared 8GB WSL2 GPU.
gpu_settle() {  # <min_free_mib> (default 5000)
    local need="${1:-5000}" waited=0
    while true; do
        local free
        free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
        free=${free:-0}
        if [ "$free" -ge "$need" ]; then break; fi
        if [ "$waited" -ge 180 ]; then
            log "gpu_settle: only ${free}MiB free after ${waited}s (need ${need}); proceeding anyway"
            break
        fi
        sleep 6; waited=$((waited+6))
    done
}

CFG="train/config.yaml"
LOGITS="teacher_logits/train_logits.pt"
SEEDS=(42 123 456)

maybe_train() {  # <out_dir> <label> -- <distill args...>
    local out_dir="$1"; local label="$2"; shift 2
    [[ "$1" == "--" ]] && shift
    if [ -f "$out_dir/config.json" ]; then skip "$label"; return 0; fi
    gpu_settle 5000
    log "Training $label ..."
    if py train/distill_student.py "$@" 2>&1 | tee "$LOG/${label}.log"; then
        log "$label done."
    else
        log "$label FAILED (exit) — clearing partial, settling GPU, retrying once ..."
        rm -rf "$out_dir"; sleep 20; gpu_settle 5000
        py train/distill_student.py "$@" 2>&1 | tee -a "$LOG/${label}.log"
        log "$label done (after retry)."
    fi
}

# ── Phase 0a: teacher QLoRA retrain on clean train ───────────────────────────
log "=== Phase 0a: Teacher QLoRA retrain (clean train) ==="
if [ -f "models/teacher/adapter_config.json" ]; then
    skip "teacher"
else
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        py train/finetune_teacher_qlora.py --config "$CFG" 2>&1 | tee "$LOG/clean_teacher.log"
    log "teacher done."
fi

# ── Phase 0b: teacher logits over clean train ────────────────────────────────
log "=== Phase 0b: Teacher logits (clean train) ==="
if [ -f "$LOGITS" ]; then
    skip "teacher_logits"
else
    py train/save_teacher_logits.py --config "$CFG" --output "$LOGITS" \
        2>&1 | tee "$LOG/clean_logits.log"
    log "teacher_logits done."
fi

# ── Phase 1: 3-seed CodeT5+KD ────────────────────────────────────────────────
log "=== Phase 1: 3-seed CodeT5+KD ==="
for S in "${SEEDS[@]}"; do
    maybe_train "models/student/codet5_s${S}" "codet5_s${S}" \
        --config "$CFG" --student codet5 --logits "$LOGITS" --seed "$S"
done

# ── Phase 2: 3-seed DistilBERT ───────────────────────────────────────────────
log "=== Phase 2: 3-seed DistilBERT ==="
for S in "${SEEDS[@]}"; do
    maybe_train "models/student/distilbert_s${S}" "distilbert_s${S}" \
        --config "$CFG" --student distilbert --logits "$LOGITS" --seed "$S"
done

# ── Phase 3a: CodeBERT supervised baseline ───────────────────────────────────
log "=== Phase 3a: CodeBERT supervised ==="
maybe_train "models/student/codebert_supervised" "codebert_supervised" \
    --config "$CFG" --student codebert --logits "$LOGITS" --alpha 1.0

# ── Phase 3b: 3-seed CodeT5 no-KD (alpha=1) ──────────────────────────────────
# Explicit --out_dir: default tag would be codet5_s{S}_supervised; benchmark
# expects codet5_supervised_s{S}.
log "=== Phase 3b: 3-seed CodeT5 no-KD (alpha=1) ==="
for S in "${SEEDS[@]}"; do
    maybe_train "models/student/codet5_supervised_s${S}" "codet5_supervised_s${S}" \
        --config "$CFG" --student codet5 --logits "$LOGITS" --alpha 1.0 --seed "$S" \
        --out_dir "models/student/codet5_supervised_s${S}"
done

# ── Phase 4: 3-seed CodeT5 focal (gamma=2) ───────────────────────────────────
log "=== Phase 4: 3-seed CodeT5 focal (gamma=2) ==="
for S in "${SEEDS[@]}"; do
    maybe_train "models/student/codet5_focal2_s${S}" "codet5_focal2_s${S}" \
        --config "$CFG" --student codet5 --logits "$LOGITS" --focal_gamma 2.0 --seed "$S"
done

# ── Phase 5: high-res IG ─────────────────────────────────────────────────────
log "=== Phase 5: High-res IG (200 steps) ==="
gpu_settle 4000
if [ -f "results/ig_highres_summary.json" ]; then skip "ig_highres"; else
    py explain/ig_highres.py --config "$CFG" --model "models/student/codet5_s42" \
        --n_steps 200 2>&1 | tee "$LOG/clean_ig_highres.log"
    log "IG done."
fi

# ── Phase 6: benchmark (+ Slither + bootstrap CIs) ───────────────────────────
log "=== Phase 6: Benchmark + Slither + bootstrap CIs ==="
gpu_settle 4000
py eval/benchmark.py --config "$CFG" --output results/benchmark_table_clean.csv \
    --skip_teacher 2>&1 | tee "$LOG/clean_benchmark.log"
cp results/benchmark_full.json results/benchmark_full_clean.json 2>/dev/null || true

# Standalone Slither (version-correct solc) on clean test
log "=== Phase 6b: Slither on clean test ==="
if [ -f "results/slither_metrics.json" ]; then skip "slither"; else
    py eval/slither_eval.py --config "$CFG" --timeout 25 \
        2>&1 | tee "$LOG/clean_slither.log"
fi

# ── Phase 6c: chain comparison ───────────────────────────────────────────────
log "=== Phase 6c: PureChain vs Sepolia ==="
if [ -f "results/chain_comparison.json" ]; then skip "chain_comparison"; else
    py eval/chain_comparison.py --config "$CFG" \
        2>&1 | tee "$LOG/clean_chain.log" || log "chain comparison skipped (no key)"
fi

# ── Phase 7: figures ─────────────────────────────────────────────────────────
log "=== Phase 7: Figures ==="
py scripts/generate_figures.py 2>&1 | tee "$LOG/clean_figures.log" || true

log "=================================================="
log " CLEAN PIPELINE COMPLETE"
log "=================================================="
log "  Splits      : data/splits_clean (0 leakage)"
log "  Benchmark   : results/benchmark_full_clean.json"
log "  Slither     : results/slither_metrics.json"
log "  Bootstrap   : results/bootstrap_ci.json"
