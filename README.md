# Lightweight & Explainable Smart Contract Vulnerability Detection

**Paper 3 of 3 — NSL Lab, University of Queensland**
**Supervisor: Prof. Dong-Seong Kim**
**Target journal: IEEE Transactions on Dependable and Secure Computing (TDSC, IF 7.94)**

---

## Overview

This repository implements a lightweight smart contract vulnerability detection system combining:

- **Knowledge Distillation** — CodeLlama-7B (QLoRA teacher) → CodeT5-small (student, 60 M params)
- **Dual-attribution Explainability** — Attention heatmaps + Integrated Gradients (Captum), validated by Spearman ρ ≥ 0.70
- **On-chain Prediction Logging** — Immutable audit trail on PureChain (Chain ID 900520900520, gas-free PoA² consensus)
- **Static Analysis Gate** — PureChain built-in Slither/Mythril audit before every on-chain log

The system detects five vulnerability classes across Ethereum, BSC, and Polygon contracts:
`Reentrancy` · `IntegerOverflow` · `AccessControl` · `TimestampDependence` · `UncheckedCall` · `Clean`

---

## Hardware Requirements

| Component | Spec |
|---|---|
| GPU | NVIDIA RTX 3050 (8 GB VRAM) — hard ceiling |
| RAM | 32 GB DDR4 (CPU offloads optimizer states) |
| CPU | Intel i5-12400F or equivalent |
| OS | Windows 11 / Linux |

> **VRAM budget**: CodeLlama-7B at NF4 4-bit = ~3.5 GB. Student training = ~6 GB total. Never attempt FP16 teacher on this GPU.

---

## Installation

### 1. Python environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / Mac
source venv/bin/activate

pip install --upgrade pip
```

### 2. PyTorch with CUDA 12.1

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Expected: True  NVIDIA GeForce RTX 3050
```

### 3. All other dependencies

```bash
pip install -r requirements.txt
```

### 4. PureChain SDK + Solidity compiler

```bash
pip install purechainlib==2.1.7
python -c "import solcx; solcx.install_solc('0.8.19')"
```

### 5. Environment variables

```bash
cp .env.example .env
# Edit .env and set PURECHAIN_PRIVATE_KEY (no 0x prefix)
```

### 6. Verify everything

```bash
python scripts/verify_env.py
# All checks must print PASS before proceeding
```

---

## Quick Reproduction (no re-training)

Download released weights and reproduce all evaluation results:

```bash
bash scripts/reproduce.sh
# Add --skip_purechain to skip on-chain steps
```

This runs: env check → dataset download → weight download → benchmark → explainability → ablations → figures.

---

## Full Pipeline (training from scratch)

Run each step in order. Each step produces artifacts consumed by the next.

```bash
# 0. Verify environment
python scripts/verify_env.py

# 1. Download & preprocess dataset (SmartBugs + SolidiFI + Messi-Q)
python scripts/preprocess.py --config train/config.yaml

# 2. Fine-tune teacher (CodeLlama-7B, QLoRA NF4, ~3.5 GB VRAM)
python train/finetune_teacher_qlora.py --config train/config.yaml
# If CUDA OOM: add --model bigcode/starcoder2-3b --precision fp16

# 3. Save teacher logits for offline KD
python train/save_teacher_logits.py --config train/config.yaml

# 4. Distill students
python train/distill_student.py --student codet5    --config train/config.yaml
python train/distill_student.py --student distilbert --config train/config.yaml

# 5. Dual attribution explainability
python explain/attention_viz.py        --model models/student/codet5 --data data/splits/test
python explain/integrated_gradients.py --model models/student/codet5 --data data/splits/test --n_steps 100
python explain/correlation.py          # prints Spearman ρ — must be ≥ 0.70

# 6. Deploy VulnerabilityLogger to PureChain
python deploy/deploy_logger.py         # saves address + ABI to results/

# 7. Benchmark all models
python eval/benchmark.py --config train/config.yaml --output results/benchmark_table.csv

# 8. PureChain performance suite
python eval/purechain_perf.py

# 9. End-to-end inference demo
python deploy/inference_pipeline.py --contract data/raw/sample_contract.sol

# 10. Ablation studies
python eval/ablation.py --type model_size
python eval/ablation.py --type attribution
python eval/ablation.py --type kd_temperature
python eval/ablation.py --type teacher_model
python eval/ablation.py --type cross_chain

# 11. Generate paper figures
python scripts/generate_figures.py
```

---

## Project Structure

```
paper3/
├── .env                           # private key (gitignored)
├── .env.example                   # template
├── requirements.txt
├── data/
│   ├── raw/                       # cloned open-source contract repos
│   ├── processed/
│   └── splits/
│       ├── train/ val/ test/      # HuggingFace Dataset format
│       ├── polygon_only/          # held-out cross-chain ablation set
│       ├── label_map.json         # {class_name: index}
│       ├── class_weights.pt       # for weighted CE loss
│       └── sampler_weights.pt     # for WeightedRandomSampler (mirrors SMOTE)
├── teacher_logits/
│   └── train_logits.pt            # offline KD soft labels
├── models/
│   ├── teacher/                   # QLoRA adapter weights (~200 MB)
│   └── student/
│       ├── codet5/                # fine-tuned CodeT5-small
│       └── distilbert/            # fine-tuned DistilBERT
├── contracts/
│   └── VulnerabilityLogger.sol    # PureChain logging contract
├── train/
│   ├── config.yaml                # single source of truth — all hyperparameters
│   ├── finetune_teacher_qlora.py
│   ├── save_teacher_logits.py
│   └── distill_student.py
├── explain/
│   ├── attention_viz.py           # attention heatmaps (heuristic)
│   ├── integrated_gradients.py    # Captum IG (ground truth attribution)
│   └── correlation.py             # Spearman ρ validation
├── eval/
│   ├── benchmark.py               # all models, 3-seed mean ± std
│   ├── ablation.py                # 4 ablations + cross-chain test
│   └── purechain_perf.py          # latency / TPS / ESG
├── deploy/
│   ├── deploy_logger.py           # deploys contract, saves ABI
│   └── inference_pipeline.py      # ML → Slither → PureChain log
├── scripts/
│   ├── verify_env.py
│   ├── preprocess.py              # dataset download + split + SMOTE
│   ├── download_weights.py        # HuggingFace Hub download
│   ├── generate_figures.py        # all paper figures
│   └── reproduce.sh               # one-command reproduction
└── results/
    ├── benchmark_table.csv
    ├── benchmark_full.json
    ├── ablation_results.json
    ├── correlation_report.json
    ├── purechain_performance.json
    ├── contract_address.txt        # deployed logger address
    ├── logger_abi.json             # contract ABI (loaded by inference pipeline)
    ├── attention_heatmaps/
    ├── ig_attributions/
    └── purechain_logs/
```

---

## Architecture

```
Smart Contract Source Code
          │
          ▼
  ┌───────────────────┐
  │  CodeT5-small     │  ← distilled from CodeLlama-7B (QLoRA NF4)
  │  (60M params)     │    via offline Knowledge Distillation (T=4, α=0.5)
  └───────┬───────────┘
          │ prediction + confidence
          ▼
  ┌───────────────────┐     ┌──────────────────────┐
  │  Attention Viz    │──── │ Integrated Gradients  │
  │  (heuristic)      │  ↕  │ (Captum, axiomatic)   │
  └───────────────────┘  ρ≥0.70  └──────────────────────┘
          │                        Spearman ρ validation
          ▼
  ┌───────────────────┐
  │  PureChain Audit  │  Slither (fast gate) + optional Mythril (deep scan)
  │  pc.audit()       │
  └───────┬───────────┘
          │ audit_passed
          ▼
  ┌───────────────────┐
  │ VulnerabilityLogger│  On-chain immutable log (gas=0, ~487ms latency)
  │ .sol on PureChain  │  Chain ID: 900520900520
  └───────────────────┘
```

---

## Dataset

Multi-chain smart contract dataset. Sources (tried in priority order):

| Priority | Source | URL |
|---|---|---|
| 1 | Paper 1 Zenodo (enable in config.yaml when DOI live) | placeholder |
| 2 | SmartBugs Curated | github.com/smartbugs/smartbugs-curated |
| 3 | SolidiFI-benchmark | github.com/smartbugs/SolidiFI-benchmark |
| 4 | Messi-Q SC Dataset | github.com/Messi-Q/Smart-Contract-Dataset |

Splits: 70% train / 15% val / 15% test, stratified by vulnerability type.
Polygon-only held-out set extracted before splitting for cross-chain ablation.

### Imbalance handling (two-stage)

| Stage | Method | Applied to |
|---|---|---|
| A | SMOTE on pretrained CodeT5 CLS embeddings | Embedding-only baselines |
| B | WeightedRandomSampler (SMOTE-derived ratios) | Tokenizer-based training (CodeT5, DistilBERT) |
| Both | Weighted cross-entropy loss | All training runs |

> Synthetic SMOTE embeddings have no corresponding source code and are intentionally **not** fed through tokenizer-based models — doing so would require inverting embeddings to text, which is invalid. Stage B achieves the same oversampling effect safely.

---

## Explainability

**Why dual attribution?**

Attention weights alone are not reliable explanations (Jain & Wallace, 2019). We validate attention using Integrated Gradients (axiomatic, Sundararajan et al., 2017):

- Spearman ρ ≥ 0.70 → attention is a valid fast proxy; both shown in paper
- Spearman ρ < 0.70 → attention maps removed from paper; only IG reported

IG convergence delta must be < 0.05 for all reported attributions. Rerun with `--n_steps 100` or `200` if warnings appear.

---

## PureChain Network

| Property | Value |
|---|---|
| SDK | `purechainlib==2.1.7` |
| RPC URL | `https://purechainnode.com:8547` |
| Chain ID | 900520900520 |
| Gas price | 0 (all operations free) |
| Consensus | PoA² (Proof-of-Authority and Association) |
| Avg tx latency | ~487 ms |
| Energy per tx | 0.029 J |
| CO₂ per tx | ~0.000054 gCO₂ |

CO₂ comparison: **99.9998% less** than Ethereum PoW per deployment prediction.

### Stress test ceiling

The system is tested at 10 / 25 / 50 req/s. The 50 req/s ceiling is a **hardware limit on ML inference** (RTX 3050 CodeT5-small throughput), not a PureChain network limit. PureChain itself supports higher TPS.

---

## Expected Results

| Model | F1 (macro) | Latency (ms) | VRAM (MB) | Params |
|---|---|---|---|---|
| Slither (static) | — | — | 0 | 0 |
| Mythril (static) | — | — | 0 | 0 |
| DistilBERT (student B) | — | — | ~264 | 66 M |
| **CodeT5-small (student A)** | **≥ 85%** | **≤ 80** | **≤ 500** | **60 M** |
| CodeLlama-7B QLoRA (teacher) | ≥ 90% | baseline | ~3,500 | 7 B |

**Spearman ρ (attention vs IG): ≥ 0.70**
All metrics reported as mean ± std over 3 evaluation seeds (42, 123, 456).

---

## Key Design Decisions & Trade-offs

| Decision | Trade-off | Mitigation |
|---|---|---|
| QLoRA NF4 teacher | Slight F1 gap vs FP16 | Documented in Ablation 4; Dettmers 2023 shows gap < 1% |
| Offline KD | Logits frozen | Accepted; teacher deterministic — identical to online KD |
| CodeT5-small student | ~5% F1 below teacher | Main claim: 3× latency reduction justifies the gap |
| Attention as explanation | Not always faithful | Validated by IG (ρ ≥ 0.70); attention = proxy only |
| Slither default gate | Misses edge cases | Deep scan flag for high-confidence (≥ 85%) predictions |
| 50 req/s ceiling | Cannot claim 100 req/s | Honest degradation curve; bottleneck is ML, not PureChain |
| Open `log()` access | Anyone can write entries | `contractHash` links to verifiable source; research context |
| SMOTE Stage A only | No synthetic source code | WeightedRandomSampler (Stage B) handles tokenizer training |

---

## Security Checklist

Before paper submission:

- [ ] `.env` in `.gitignore` — private key never committed
- [ ] `PURECHAIN_PRIVATE_KEY` via `os.getenv()` everywhere
- [ ] `VulnerabilityLogger.sol` deployed on testnet (not mainnet) for experiments
- [ ] `require(confidence <= 100)` guard verified
- [ ] IG convergence delta < 0.05 for all reported attributions
- [ ] SMOTE applied only to train split
- [ ] Pretrained (not fine-tuned) CodeT5-small used for SMOTE embeddings
- [ ] Seed=42 set in all: Python, NumPy, PyTorch, SMOTE
- [ ] Teacher logits saved before any student training
- [ ] Model weights released on HuggingFace Hub: `nsl-lab/paper3-sc-vuln`

---

## References

1. Hinton et al., 2015 — Distilling the Knowledge in a Neural Network. NeurIPS Workshop.
2. Jain & Wallace, 2019 — Attention is not Explanation. NAACL.
3. Sundararajan et al., 2017 — Axiomatic Attribution for Deep Networks (IG). ICML.
4. Dettmers et al., 2023 — QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS.
5. Mirzadeh et al., 2020 — Improved KD via Teacher Assistant. AAAI.
6. Ahakonye et al., 2025 — PureChain-enhanced FL for IDS. ScienceDirect.
7. PureChain Team, 2025 — purechainlib v2.1.7. PyPI.

---

## Citation

```bibtex
@article{paper3_sc_vuln_2025,
  title   = {Lightweight and Explainable Smart Contract Vulnerability Detection
             via Knowledge Distillation and On-chain Audit Logging},
  author  = {[Authors]},
  journal = {IEEE Transactions on Dependable and Secure Computing},
  year    = {2025},
  note    = {Under review}
}
```
