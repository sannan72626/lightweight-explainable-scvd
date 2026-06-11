"""
Ablation studies runner.

Ablation 1 — Model size (Full LLM vs Distilled)
Ablation 2 — Attribution method (attention-only vs IG-only vs Dual)
Ablation 3 — KD temperature sensitivity (T ∈ {2, 4, 6})
Ablation 4 — Teacher model quality (CodeLlama QLoRA vs StarCoder2-3B FP16)
Cross-chain — Generalization to Polygon-only held-out set
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

# Ensure project root is on sys.path so `eval.benchmark` is importable
# whether this script is run as `python eval/ablation.py` or `python -m eval.ablation`
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import yaml
from datasets import load_from_disk
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from eval.benchmark import evaluate_model, load_config, run_multi_seed


# ── Ablation 1: model size ────────────────────────────────────────────────────

def ablation_model_size(cfg: dict, device) -> dict:
    """Compare all model checkpoints on test set. Loads benchmark_full.json if present."""
    print("\n[Ablation 1] Model size vs performance ...")
    bench_path = Path("results/benchmark_full.json")
    if bench_path.exists():
        print("  Using existing benchmark_full.json")
        return json.load(open(bench_path))

    print("  benchmark_full.json not found. Run eval/benchmark.py first.")
    return {}


# ── Ablation 2: attribution method ────────────────────────────────────────────

def ablation_attribution(cfg: dict) -> dict:
    """
    Compare explanation faithfulness across three modes:
      - attention_only: use only attention weights
      - ig_only:        use only IG attributions
      - dual:           both (validated by Spearman ρ ≥ 0.70)

    Reads results from correlation.py (results/correlation_report.json).
    User-study metrics (5 participants, 20 contracts each) must be entered
    manually from the human evaluation session.
    """
    print("\n[Ablation 2] Attribution method comparison ...")
    corr_path = Path("results/correlation_report.json")
    if not corr_path.exists():
        print("  correlation_report.json not found. Run explain/correlation.py first.")
        return {}

    report = json.load(open(corr_path))
    result = {
        "corpus_rho":         report["corpus_rho"],
        "mean_rho":           report["mean_rho"],
        "std_rho":            report["std_rho"],
        "threshold":          report["threshold"],
        "pass":               report["corpus_rho"] >= report["threshold"],
        "per_sample_pass":    report["per_sample_pass"],
        "note": (
            "Dual attribution (attention + IG) is the recommended mode. "
            "Attention is presented as a fast proxy ONLY when ρ ≥ 0.70. "
            "User-study results (faithfulness ratings) must be added manually."
        ),
    }
    print(f"  Corpus ρ = {result['corpus_rho']:.3f}  "
          f"({'PASS' if result['pass'] else 'FAIL'})")
    return result


# ── Ablation 3: KD temperature ────────────────────────────────────────────────

def ablation_kd_temperature(cfg: dict, device) -> dict:
    """
    Evaluate student models trained at different KD temperatures.
    Requires pre-trained checkpoints at models/student/codet5_T{temp}/
    (train distill_student.py with --temp override for each temperature).
    """
    print("\n[Ablation 3] KD temperature sensitivity ...")
    temps   = cfg["ablation"]["kd_temperatures"]   # [2, 4, 6]
    seeds   = cfg["ablation"]["eval_seeds"]
    splits  = Path(cfg["data"]["splits_dir"])
    test_ds = load_from_disk(str(splits / "test"))
    results = {}

    for T in temps:
        model_dir = Path(f"models/student/codet5_T{T}")
        if not model_dir.exists():
            print(f"  T={T}: checkpoint not found at {model_dir} — skipping")
            print(f"         Retrain with: python train/distill_student.py "
                  f"--student codet5 --temp {T}")
            results[f"T{T}"] = None
            continue

        print(f"  Evaluating T={T} ...")
        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), num_labels=cfg["num_labels"]
        ).to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=False)

        metrics = run_multi_seed(
            model, tokenizer, test_ds,
            cfg["student_codet5"]["max_length"],
            cfg["num_labels"], device, seeds
        )
        results[f"T{T}"] = {
            "temperature": T,
            "f1_macro": metrics["f1_macro"],
        }
        print(f"    F1 = {metrics['f1_macro']['mean']:.3f} ± {metrics['f1_macro']['std']:.3f}")
        del model

    return results


# ── Ablation 4: teacher model quality ─────────────────────────────────────────

def ablation_teacher_model(cfg: dict, device) -> dict:
    """
    Compare students distilled from two teachers:
      A: CodeLlama-7B QLoRA  (models/student/codet5)
      B: StarCoder2-3B FP16  (models/student/codet5_starcoder)

    Requires both student checkpoints to exist.
    """
    print("\n[Ablation 4] Teacher model quality ...")
    seeds   = cfg["ablation"]["eval_seeds"]
    splits  = Path(cfg["data"]["splits_dir"])
    test_ds = load_from_disk(str(splits / "test"))
    results = {}

    checkpoints = {
        "CodeLlama-7B QLoRA teacher": "models/student/codet5",
        "StarCoder2-3B FP16 teacher": "models/student/codet5_starcoder",
    }

    for label, model_dir in checkpoints.items():
        if not Path(model_dir).exists():
            print(f"  {label}: checkpoint not found at {model_dir} — skipping")
            results[label] = None
            continue

        print(f"  Evaluating {label} ...")
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, num_labels=cfg["num_labels"]
        ).to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)

        metrics = run_multi_seed(
            model, tokenizer, test_ds,
            cfg["student_codet5"]["max_length"],
            cfg["num_labels"], device, seeds
        )
        results[label] = {"f1_macro": metrics["f1_macro"]}
        print(f"    F1 = {metrics['f1_macro']['mean']:.3f} ± {metrics['f1_macro']['std']:.3f}")
        del model

    return results


# ── Cross-chain generalization ────────────────────────────────────────────────

def ablation_cross_chain(cfg: dict, device) -> dict:
    """
    Evaluate CodeT5-small student on Polygon-only held-out set.
    Expected: F1 drop ≤ 5% vs main test set (EVM bytecode is chain-agnostic).
    """
    print("\n[Cross-chain] Generalization to Polygon-only set ...")
    splits    = Path(cfg["data"]["splits_dir"])
    poly_path = splits / "polygon_only"
    test_path = splits / "test"

    if not poly_path.exists() or not any(poly_path.iterdir()):
        print(f"  {poly_path} not found or empty — skipping cross-chain eval.")
        return {"note": "polygon_only data not available"}

    seeds     = cfg["ablation"]["eval_seeds"]
    model_dir = "models/student/codet5"

    if not Path(model_dir).exists():
        print(f"  {model_dir} not found. Train student first.")
        return {}

    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, num_labels=cfg["num_labels"]
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    max_length = cfg["student_codet5"]["max_length"]

    # Main test set baseline
    test_ds   = load_from_disk(str(test_path))
    poly_ds   = load_from_disk(str(poly_path))

    main_metrics = run_multi_seed(model, tokenizer, test_ds, max_length,
                                  cfg["num_labels"], device, seeds)
    poly_metrics = run_multi_seed(model, tokenizer, poly_ds, max_length,
                                  cfg["num_labels"], device, seeds)

    main_f1 = main_metrics["f1_macro"]["mean"]
    poly_f1 = poly_metrics["f1_macro"]["mean"]
    drop    = main_f1 - poly_f1

    print(f"  Main test F1 : {main_f1:.3f}")
    print(f"  Polygon F1   : {poly_f1:.3f}")
    print(f"  F1 drop      : {drop:.3f}  ({'OK ≤5%' if drop <= 0.05 else 'WARN >5%'})")

    del model
    return {
        "main_test_f1": main_metrics["f1_macro"],
        "polygon_f1":   poly_metrics["f1_macro"],
        "f1_drop":      drop,
        "passes_threshold": drop <= 0.05,
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train/config.yaml")
    parser.add_argument("--type",   required=True,
                        choices=["model_size", "attribution", "kd_temperature",
                                 "teacher_model", "cross_chain", "all"])
    args = parser.parse_args()

    cfg    = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path("results").mkdir(exist_ok=True)

    ablation_results = {}

    run_all = (args.type == "all")

    if run_all or args.type == "model_size":
        ablation_results["model_size"] = ablation_model_size(cfg, device)

    if run_all or args.type == "attribution":
        ablation_results["attribution"] = ablation_attribution(cfg)

    if run_all or args.type == "kd_temperature":
        ablation_results["kd_temperature"] = ablation_kd_temperature(cfg, device)

    if run_all or args.type == "teacher_model":
        ablation_results["teacher_model"] = ablation_teacher_model(cfg, device)

    if run_all or args.type == "cross_chain":
        ablation_results["cross_chain"] = ablation_cross_chain(cfg, device)

    out_path = "results/ablation_results.json"
    # Merge with existing if present
    if Path(out_path).exists():
        existing = json.load(open(out_path))
        existing.update(ablation_results)
        ablation_results = existing

    with open(out_path, "w") as f:
        json.dump(ablation_results, f, indent=2, default=str)
    print(f"\nAblation results saved → {out_path}")


if __name__ == "__main__":
    main()
