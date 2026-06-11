#!/usr/bin/env bash
# reproduce.sh — Reproduce all evaluation results without re-training.
#
# FIX #8: Concrete reproduce script. Skips training steps; downloads released
# weights from HuggingFace Hub and runs evaluation + figure generation only.
# Full pipeline (including training) is documented in CLAUDE.md Step-by-step.
#
# Prerequisites:
#   1. python -m venv venv && source venv/bin/activate
#   2. pip install torch --index-url https://download.pytorch.org/whl/cu121
#   3. pip install -r requirements.txt
#   4. cp .env.example .env && fill in PURECHAIN_PRIVATE_KEY
#   5. python scripts/verify_env.py   # must print all PASS
#
# Usage:
#   bash scripts/reproduce.sh
#   bash scripts/reproduce.sh --skip_purechain   # skip on-chain steps

set -euo pipefail

SKIP_PURECHAIN=false
for arg in "$@"; do
    [[ "$arg" == "--skip_purechain" ]] && SKIP_PURECHAIN=true
done

echo "========================================================"
echo " Paper 3 Reproduction Script — NSL Lab, UQ"
echo " Reproducing: eval + figures (no training)"
echo "========================================================"
echo ""

# ── Step 0: verify environment ────────────────────────────────────────────────
echo "[0/8] Verifying environment ..."
python scripts/verify_env.py
echo ""

# ── Step 1: download dataset splits (indices only, not raw code) ──────────────
echo "[1/8] Downloading dataset split indices ..."
# If paper1 Zenodo DOI is live: wget https://zenodo.org/record/PLACEHOLDER/splits.zip
# Otherwise: run preprocess.py to regenerate from open-source repos
if [ ! -d "data/splits/test" ]; then
    echo "  data/splits/test not found — running preprocess.py"
    echo "  (This downloads SmartBugs + SolidiFI; takes ~10-15 min)"
    python scripts/preprocess.py --config train/config.yaml
else
    echo "  data/splits/ already present — skipping"
fi
echo ""

# ── Step 2: download released model weights ───────────────────────────────────
echo "[2/8] Downloading model weights from HuggingFace Hub ..."
python scripts/download_weights.py --model codet5 distilbert
# Note: teacher (CodeLlama-7B QLoRA) is large (~3.5 GB). Download separately if needed:
#   python scripts/download_weights.py --model teacher
echo ""

# ── Step 3: benchmark all student models ─────────────────────────────────────
echo "[3/8] Running benchmark (3 seeds — takes ~10-20 min) ..."
python eval/benchmark.py \
    --config train/config.yaml \
    --output results/benchmark_table.csv \
    --skip_teacher   # teacher eval is slow; remove flag if weights downloaded
echo ""

# ── Step 4: explainability (attention + IG) ───────────────────────────────────
echo "[4/8] Computing attention heatmaps (100 contracts) ..."
python explain/attention_viz.py \
    --config    train/config.yaml \
    --model     models/student/codet5 \
    --data      data/splits/test \
    --n_samples 100
echo ""

echo "[4b/8] Computing IG attributions (n_steps=100 for publication quality) ..."
python explain/integrated_gradients.py \
    --config    train/config.yaml \
    --model     models/student/codet5 \
    --data      data/splits/test \
    --n_samples 100 \
    --n_steps   100 \
    --baseline  zero
echo ""

echo "[4c/8] Computing Spearman correlation (attention vs IG) ..."
python explain/correlation.py \
    --attn_summary results/attention_summary.json \
    --ig_dir       results/ig_attributions \
    --output       results/correlation_report.json
echo ""

# ── Step 5: ablation studies ──────────────────────────────────────────────────
echo "[5/8] Running ablation studies ..."
python eval/ablation.py --config train/config.yaml --type attribution
python eval/ablation.py --config train/config.yaml --type model_size
python eval/ablation.py --config train/config.yaml --type cross_chain
# Temperature ablation requires checkpoints at models/student/codet5_T{2,4,6}/
# Skip if not re-training: KD temperature results are in released JSON
echo ""

# ── Step 6: PureChain performance (optional — requires testnet access) ────────
if [ "$SKIP_PURECHAIN" = false ]; then
    echo "[6/8] Running PureChain performance suite (~5 min) ..."
    python eval/purechain_perf.py
else
    echo "[6/8] Skipping PureChain performance (--skip_purechain)"
fi
echo ""

# ── Step 7: generate all figures ─────────────────────────────────────────────
echo "[7/8] Generating paper figures ..."
python scripts/generate_figures.py
echo ""

# ── Step 8: print summary ────────────────────────────────────────────────────
echo "[8/8] Results summary:"
echo "  Benchmark table : results/benchmark_table.csv"
echo "  Full metrics    : results/benchmark_full.json"
echo "  Ablations       : results/ablation_results.json"
echo "  Correlation     : results/correlation_report.json"
echo "  Figures         : results/fig_*.png"
[ -f "results/purechain_performance.json" ] && \
    echo "  PureChain perf  : results/purechain_performance.json"
echo ""
echo "========================================================"
echo " Reproduction complete."
echo "========================================================"
