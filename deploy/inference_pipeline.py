"""
End-to-end inference pipeline: ML prediction → Slither audit → PureChain logging.

FIX #1 — LOGGER_ABI loading:
  ABI is loaded at startup from results/logger_abi.json (written by deploy_logger.py).
  The original spec left LOGGER_ABI undefined as a constant — this resolves that.

PIPELINE FLOW:
  Input:  smart contract source code (string)
  Step 1: CodeT5-small ML prediction → vuln_type + confidence
  Step 2: pc.audit() via purechainlib (Slither) → audit_passed
  Step 3: Optional pc.runSecurityLoop() if critical issues found
  Step 4: Log prediction on PureChain → immutable record
  Step 5: Return structured result

LATENCY BREAKDOWN (expected on RTX 3050):
  ML inference:     ~50-80 ms  (CodeT5-small, single contract)
  PureChain audit:  ~2-5 s     (Slither static analysis)
  PureChain log tx: ~487 ms    (blockchain tx commit)
  TOTAL per run:    ~3-6 s

Deep scan (Mythril) adds ~60-120 s but runs only for confidence ≥ 85%
or when --deep_scan flag is set.
"""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path

import torch
import yaml
from dotenv import load_dotenv
from purechainlib import PureChain
from transformers import AutoModelForSequenceClassification, AutoTokenizer

load_dotenv()


# ── FIX #1: load ABI from file ────────────────────────────────────────────────

def load_logger_config() -> tuple[str, list]:
    addr_file = Path("results/contract_address.txt")
    abi_file  = Path("results/logger_abi.json")

    assert addr_file.exists(), (
        "results/contract_address.txt not found. Run deploy/deploy_logger.py first."
    )
    assert abi_file.exists(), (
        "results/logger_abi.json not found. Run deploy/deploy_logger.py first."
    )

    address = addr_file.read_text().strip()
    abi     = json.loads(abi_file.read_text())
    return address, abi


# ── ML model ──────────────────────────────────────────────────────────────────

def load_student(model_dir: str, num_labels: int, device):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, num_labels=num_labels
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    return model, tokenizer


def predict(model, tokenizer, contract_code: str,
            vuln_classes: list[str], max_length: int, device) -> tuple[str, int]:
    enc = tokenizer(
        contract_code,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True,
    ).to(device)

    with torch.no_grad():
        logits = model(**enc).logits

    probs      = torch.softmax(logits, dim=-1).squeeze()
    pred_idx   = probs.argmax().item()
    vuln_type  = vuln_classes[pred_idx]
    confidence = int(probs[pred_idx].item() * 100)
    return vuln_type, confidence


# ── pipeline ──────────────────────────────────────────────────────────────────

async def analyze_and_log(
    contract_code: str,
    pc: PureChain,
    logger_address: str,
    logger_abi: list,
    model,
    tokenizer,
    vuln_classes: list[str],
    max_length: int,
    device,
    deep_scan: bool = False,
) -> dict:
    # ── Step 1: ML prediction ─────────────────────────────────────────────────
    vuln_type, confidence = predict(
        model, tokenizer, contract_code, vuln_classes, max_length, device
    )
    print(f"  ML: {vuln_type} (confidence={confidence}%)")

    # ── Step 2: PureChain Slither audit ───────────────────────────────────────
    print("  Running Slither audit ...")
    audit_result = await pc.audit(contract_code, tool="slither")
    critical_count = audit_result["summary"].get("critical", 0)
    high_count     = audit_result["summary"].get("high", 0)
    audit_passed   = critical_count == 0
    print(f"  Slither: critical={critical_count}, high={high_count}, "
          f"passed={audit_passed}")

    # ── Step 3: Optional deep scan (Mythril) ──────────────────────────────────
    # Always deep-scan high-confidence vulnerabilities (confidence ≥ 85)
    mythril_result = None
    if deep_scan or confidence >= 85:
        print("  Running Mythril deep scan ...")
        try:
            mythril_result = await pc.audit(contract_code, tool="mythril")
        except Exception as e:
            print(f"  Mythril unavailable: {e}. Continuing with Slither only.")

    # ── Step 4: Iterative fix loop (for high-risk contracts) ──────────────────
    loop_result = None
    if not audit_passed and high_count > 0:
        print("  Running security fix loop (max 5 iterations) ...")
        loop_result = await pc.runSecurityLoop(contract_code, max_iterations=5)

    # ── Step 5: On-chain logging ──────────────────────────────────────────────
    contract_hash = bytes.fromhex(
        hashlib.sha256(contract_code.encode()).hexdigest()
    )
    print("  Logging to PureChain ...")
    await pc.execute(
        {"address": logger_address, "abi": logger_abi},
        "log",
        contract_hash,
        vuln_type,
        confidence,
        audit_passed,
    )
    print("  On-chain log confirmed ✓")

    return {
        "vuln_type":      vuln_type,
        "confidence":     confidence,
        "audit_passed":   audit_passed,
        "critical_issues": critical_count,
        "high_issues":    high_count,
        "mythril_result": mythril_result,
        "loop_result":    loop_result,
        "on_chain":       True,
    }


# ── main ──────────────────────────────────────────────────────────────────────

async def main_async(args):
    cfg         = yaml.safe_load(open(args.config))
    vuln_classes = cfg["vuln_classes"]
    max_length   = cfg["student_codet5"]["max_length"]
    device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load logger address + ABI (FIX #1)
    logger_address, logger_abi = load_logger_config()
    print(f"Logger: {logger_address}")

    # Load student model
    model_dir = f"models/student/{args.student}"
    print(f"Loading student model from {model_dir} ...")
    model, tokenizer = load_student(model_dir, cfg["num_labels"], device)

    # PureChain connection
    key = os.getenv("PURECHAIN_PRIVATE_KEY")
    assert key, "Set PURECHAIN_PRIVATE_KEY in .env"
    pc = PureChain("testnet")
    pc.connect(key)

    # Load contract
    contract_code = Path(args.contract).read_text()
    print(f"\nAnalyzing: {args.contract}")

    result = await analyze_and_log(
        contract_code, pc, logger_address, logger_abi,
        model, tokenizer, vuln_classes, max_length, device,
        deep_scan=args.deep_scan,
    )

    print("\n── Result ──────────────────────────────────")
    for k, v in result.items():
        if v is not None and k not in ("mythril_result", "loop_result"):
            print(f"  {k}: {v}")
    print("────────────────────────────────────────────\n")

    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"Result saved → {args.output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",    default="train/config.yaml")
    parser.add_argument("--contract",  required=True,
                        help="Path to .sol file to analyze")
    parser.add_argument("--student",   default="codet5",
                        choices=["codet5", "distilbert"])
    parser.add_argument("--deep_scan", action="store_true",
                        help="Always run Mythril (slow, ~60-120s)")
    parser.add_argument("--output",    default=None,
                        help="Optional path to save JSON result")
    args = parser.parse_args()

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
