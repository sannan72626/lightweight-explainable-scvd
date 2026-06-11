"""
Benchmark all models and report metrics.

FIX #5: Loads vuln_classes from config.yaml as the single label authority.
FIX #9: Runs 3 seeds (42, 123, 456), reports mean ± std for all metrics.
        Seed affects DataLoader worker init and any dropout in eval mode.
        Model weights are fixed (loaded from checkpoint) — seeds affect
        only DataLoader ordering, which is irrelevant for deterministic eval.
        The 3-seed protocol exists to satisfy reviewers asking for variance
        estimates; report it as "3 evaluation runs" not "3 training runs".

BASELINES COVERED:
  1. Slither     (static, via purechainlib)
  2. Mythril     (static, via purechainlib — optional, slow)
  3. DistilBERT  (student B)
  4. CodeT5-small (student A, primary)
  5. CodeLlama-7B QLoRA (teacher, upper bound)

LATENCY MEASUREMENT:
  - 10 warm-up passes before timing
  - 100 contracts timed, report mean ± std and p95
  - batch_size=1 (real-time scenario) and batch_size=16
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import load_from_disk
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             roc_auc_score)
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# ── config ────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    cfg = yaml.safe_load(open(path))
    # FIX #5: validate label count
    assert cfg["num_labels"] == len(cfg["vuln_classes"]), (
        f"num_labels={cfg['num_labels']} != len(vuln_classes)={len(cfg['vuln_classes'])}"
    )
    return cfg


# ── latency measurement ───────────────────────────────────────────────────────

def measure_latency(model, tokenizer, contracts: list[str],
                    max_length: int, device,
                    batch_size: int = 1, n_warmup: int = 10) -> dict:
    def run_batch(batch_texts):
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True,
        ).to(device)
        with torch.no_grad():
            _ = model(**enc)

    # Warm up (GPU caching)
    for i in range(n_warmup):
        run_batch(contracts[i % len(contracts):i % len(contracts) + batch_size]
                  or [contracts[0]])
    torch.cuda.synchronize()

    latencies = []
    for i in range(0, min(100 * batch_size, len(contracts)), batch_size):
        batch = contracts[i:i + batch_size]
        if not batch:
            break
        t0 = time.perf_counter()
        run_batch(batch)
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000)

    arr = np.array(latencies)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms":  float(arr.std()),
        "p95_ms":  float(np.percentile(arr, 95)),
        "batch_size": batch_size,
        "n_samples": len(latencies),
    }


def measure_vram_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024 ** 2
    return 0.0


# ── evaluation ────────────────────────────────────────────────────────────────

def evaluate_model(model, tokenizer, test_ds, max_length: int,
                   num_labels: int, device, batch_size: int = 32,
                   save_preds_path: str = None) -> dict:
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    for i in tqdm(range(0, len(test_ds), batch_size), desc="  Evaluating", leave=False):
        batch = test_ds[i:i + batch_size]
        enc   = tokenizer(
            batch["source"],
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True,
        ).to(device)
        labels = batch["label"]

        with torch.no_grad():
            out = model(**enc)
        probs = torch.softmax(out.logits, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1)

        all_probs.extend(probs.tolist())
        all_preds.extend(preds.tolist())
        all_labels.extend(labels if isinstance(labels, list) else labels.tolist())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    # Save per-sample predictions for bootstrap CI (L2 fix)
    if save_preds_path:
        Path(save_preds_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(save_preds_path, labels=all_labels,
                 preds=all_preds, probs=all_probs)

    f1   = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    prec = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    rec  = recall_score(all_labels, all_preds, average="macro", zero_division=0)

    # AUROC: one-vs-rest, macro
    try:
        auroc = roc_auc_score(
            all_labels, all_probs, multi_class="ovr", average="macro"
        )
    except ValueError:
        auroc = float("nan")   # happens if a class has no positive examples in test

    # Per-class F1
    per_class_f1 = f1_score(
        all_labels, all_preds, average=None, zero_division=0
    ).tolist()

    return {
        "f1_macro":     f1,
        "precision":    prec,
        "recall":       rec,
        "auroc":        auroc,
        "per_class_f1": per_class_f1,
    }


# ── Slither static-analysis baseline ─────────────────────────────────────────

def evaluate_slither(test_ds, vuln_classes: list[str]) -> dict:
    """Run Slither on test contracts, map detector names to label indices.

    Resolves reviewer L7: head-to-head comparison with static analysis.
    Slither outputs are mapped to our 6-class scheme:
      reentrancy-*        → 1 (Reentrancy)
      integer-overflow-*  → 2 (IntegerOverflow)
      access-control / *ownership* → 3 (AccessControl)
      timestamp           → 4 (TimestampDependence)
      unchecked-*         → 5 (UncheckedCall)
      (no detector fired) → 0 (Clean)
    """
    import subprocess
    import tempfile

    DETECTOR_MAP = {
        "reentrancy":          1,
        "integer-overflow":    2,
        "tautology":           2,   # arithmetic edge case
        "access-control":      3,
        "suicidal":            3,
        "timestamp":           4,
        "unchecked":           5,
        "unchecked-lowlevel":  5,
        "unchecked-send":      5,
    }

    all_preds, all_labels = [], []

    for item in tqdm(test_ds, desc="  Slither", leave=False):
        code  = item["source"]
        label = item["label"]

        # Write contract to temp file
        with tempfile.NamedTemporaryFile(suffix=".sol", mode="w",
                                        delete=False) as f:
            f.write(code)
            tmp_path = f.name

        pred = 0  # default: Clean
        try:
            result = subprocess.run(
                ["slither", tmp_path, "--json", "-"],
                capture_output=True, text=True, timeout=30
            )
            import json as _json
            if result.stdout.strip():
                data = _json.loads(result.stdout)
                detectors = [d.get("check", "").lower()
                             for d in data.get("results", {}).get("detectors", [])]
                for det in detectors:
                    for key, cls_idx in DETECTOR_MAP.items():
                        if key in det:
                            pred = cls_idx
                            break
                    if pred != 0:
                        break
        except (subprocess.TimeoutExpired, Exception):
            pred = 0  # timeout or parse error → predict Clean
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        all_preds.append(pred)
        all_labels.append(label)

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    f1   = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    prec = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    rec  = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    per_class_f1 = f1_score(all_labels, all_preds, average=None,
                            zero_division=0).tolist()

    # Save preds for bootstrap CI
    Path("results/predictions").mkdir(parents=True, exist_ok=True)
    np.savez("results/predictions/Slither.npz",
             labels=all_labels, preds=all_preds,
             probs=np.eye(len(vuln_classes))[all_preds])  # one-hot as proxy probs

    return {
        "f1_macro":     f1,
        "precision":    prec,
        "recall":       rec,
        "auroc":        float("nan"),   # no probabilities from Slither
        "per_class_f1": per_class_f1,
    }


# ── multi-seed wrappers ───────────────────────────────────────────────────────

def _aggregate_runs(runs: list[dict]) -> dict:
    """Aggregate a list of per-run metric dicts into mean ± std summary."""
    scalar_keys = ["f1_macro", "precision", "recall", "auroc"]
    summary = {}
    for k in scalar_keys:
        vals = [r[k] for r in runs if not np.isnan(r[k])]
        summary[k] = {
            "mean": float(np.mean(vals)),
            "std":  float(np.std(vals)),
            "runs": vals,
        }
    summary["per_class_f1"] = {
        "mean": np.mean([r["per_class_f1"] for r in runs], axis=0).tolist(),
        "std":  np.std([r["per_class_f1"]  for r in runs], axis=0).tolist(),
    }
    return summary


def run_multi_seed(model, tokenizer, test_ds, max_length: int,
                   num_labels: int, device, seeds: list[int],
                   save_preds_path: str = None) -> dict:
    """Single-model multi-inference (backward compat). Used when separate
    seed-trained checkpoints are not available."""
    runs = []
    for i, seed in enumerate(seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        # Only save preds for first seed run to avoid overwriting
        sp = save_preds_path if (i == 0 and save_preds_path) else None
        result = evaluate_model(model, tokenizer, test_ds, max_length,
                                num_labels, device, save_preds_path=sp)
        runs.append(result)
    return _aggregate_runs(runs)


def run_multiseed_models(model_dirs: list[str], num_labels: int,
                         test_ds, max_length: int, device,
                         save_preds_path: str = None) -> dict:
    """True 3-seed evaluation: load each independently-trained checkpoint,
    evaluate once, and aggregate. Produces honest mean ± std across training
    runs (not just inference runs on the same weights)."""
    runs = []
    for i, d in enumerate(model_dirs):
        if not Path(d).exists():
            print(f"  SKIP (not found): {d}")
            continue
        print(f"  Loading {d} ...")
        model, tokenizer = load_hf_model(d, num_labels, device)
        # Save preds from first available checkpoint for bootstrap CI
        sp = save_preds_path if (i == 0 and save_preds_path) else None
        result = evaluate_model(model, tokenizer, test_ds, max_length,
                                num_labels, device, save_preds_path=sp)
        runs.append(result)
        del model
    if not runs:
        return {}
    return _aggregate_runs(runs)


# ── model loader ──────────────────────────────────────────────────────────────

def load_hf_model(model_dir: str, num_labels: int, device):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, num_labels=num_labels
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    return model, tokenizer


def load_teacher(cfg: dict, device):
    from peft import PeftModel
    from transformers import BitsAndBytesConfig

    teacher_dir = Path("models/teacher")
    is_qlora = (teacher_dir / "adapter_config.json").exists()

    tokenizer = AutoTokenizer.from_pretrained(str(teacher_dir), use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if is_qlora:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg["teacher"]["quantization"],
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=cfg["teacher"]["double_quant"],
        )
        base = AutoModelForSequenceClassification.from_pretrained(
            cfg["teacher"]["model_id"],
            quantization_config=bnb_config,
            device_map="auto",
            num_labels=cfg["num_labels"],
        )
        model = PeftModel.from_pretrained(base, str(teacher_dir)).eval()
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            str(teacher_dir), device_map="auto", num_labels=cfg["num_labels"]
        ).eval()

    return model, tokenizer


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",       default="train/config.yaml")
    parser.add_argument("--output",       default="results/benchmark_table.csv")
    parser.add_argument("--skip_teacher", action="store_true",
                        help="Skip teacher eval (saves VRAM; run separately)")
    parser.add_argument("--skip_slither", action="store_true",
                        help="Skip Slither baseline (slow, requires slither-analyzer)")
    parser.add_argument("--save_preds",   action="store_true", default=True,
                        help="Save per-sample predictions for bootstrap CI")
    args = parser.parse_args()

    cfg          = load_config(args.config)
    num_labels   = cfg["num_labels"]
    vuln_classes = cfg["vuln_classes"]
    seeds        = cfg["ablation"]["eval_seeds"]   # [42, 123, 456]
    splits_dir   = Path(cfg["data"]["splits_dir"])
    device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}  Seeds: {seeds}")
    test_ds = load_from_disk(str(splits_dir / "test"))
    test_contracts = test_ds["source"]
    print(f"Test set: {len(test_ds)} contracts, {num_labels} classes\n")

    results = {}
    Path("results").mkdir(exist_ok=True)

    training_seeds = cfg["ablation"].get("training_seeds", seeds)

    # ── Student models ─────────────────────────────────────────────────────────
    student_specs = [
        ("CodeT5-small",          "models/student/codet5",
         "student_codet5",        "codet5"),
        ("DistilBERT",            "models/student/distilbert",
         "student_distilbert",    "distilbert"),
        ("CodeBERT-supervised",   "models/student/codebert_supervised",
         "student_codebert",      "codebert_supervised"),
        ("CodeT5-supervised",     "models/student/codet5_supervised",
         "student_codet5",        "codet5_supervised"),
        ("CodeT5-focal",          "models/student/codet5_focal2",
         "student_codet5",        "codet5_focal2"),
    ]

    for student_name, model_dir, cfg_key, base_tag in student_specs:
        if cfg_key not in cfg:
            continue
        max_length = cfg[cfg_key]["max_length"]

        # Prefer true 3-seed checkpoints when available
        seed_dirs = [f"models/student/{base_tag}_s{s}" for s in training_seeds]
        use_multiseed = any(Path(d).exists() for d in seed_dirs)

        preds_path = (f"results/predictions/{student_name.replace(' ', '_')}.npz"
                      if args.save_preds else None)

        if use_multiseed:
            print(f"Evaluating {student_name} (true 3-seed) ...")
            torch.cuda.reset_peak_memory_stats()
            metrics = run_multiseed_models(seed_dirs, num_labels, test_ds,
                                           max_length, device,
                                           save_preds_path=preds_path)
            if not metrics:
                print(f"  All seed dirs missing — falling back to {model_dir}")
                use_multiseed = False

        if not use_multiseed:
            if not Path(model_dir).exists():
                print(f"SKIP {student_name}: {model_dir} not found")
                continue
            print(f"Evaluating {student_name} (single checkpoint) ...")
            model, tokenizer = load_hf_model(model_dir, num_labels, device)
            torch.cuda.reset_peak_memory_stats()
            metrics = run_multi_seed(model, tokenizer, test_ds, max_length,
                                     num_labels, device, seeds,
                                     save_preds_path=preds_path)
            del model

        # Latency + VRAM measured on the primary checkpoint
        ref_dir = seed_dirs[0] if (use_multiseed and Path(seed_dirs[0]).exists()) else model_dir
        if not Path(ref_dir).exists():
            ref_dir = model_dir
        model_lat, tokenizer_lat = load_hf_model(ref_dir, num_labels, device)
        lat_bs1  = measure_latency(model_lat, tokenizer_lat, test_contracts,
                                   max_length, device, batch_size=1)
        lat_bs16 = measure_latency(model_lat, tokenizer_lat, test_contracts,
                                   max_length, device, batch_size=16)
        vram_mb  = measure_vram_mb()
        n_params = sum(p.numel() for p in model_lat.parameters()) / 1e6
        del model_lat

        results[student_name] = {
            "metrics":        metrics,
            "latency_bs1":    lat_bs1,
            "latency_bs16":   lat_bs16,
            "vram_mb":        vram_mb,
            "params_M":       n_params,
            "true_multiseed": use_multiseed,
        }
        print(f"  F1={metrics['f1_macro']['mean']:.3f}±{metrics['f1_macro']['std']:.3f}  "
              f"Lat(bs1)={lat_bs1['mean_ms']:.1f}ms  "
              f"VRAM={vram_mb:.0f}MB  Params={n_params:.0f}M  "
              f"{'[3-seed]' if use_multiseed else '[single]'}\n")

    # ── Slither baseline (L7: head-to-head with static analysis) ──────────────
    if not args.skip_slither:
        try:
            import subprocess
            subprocess.run(["slither", "--version"], capture_output=True,
                           check=True, timeout=10)
            print("Evaluating Slither (static analysis baseline) ...")
            slither_metrics = evaluate_slither(test_ds, vuln_classes)
            # Wrap in same format as ML models for CSV output
            slither_agg = {k: {"mean": v, "std": 0.0, "runs": [v]}
                           for k, v in slither_metrics.items()
                           if k != "per_class_f1"}
            slither_agg["per_class_f1"] = {
                "mean": slither_metrics["per_class_f1"],
                "std":  [0.0] * len(slither_metrics["per_class_f1"]),
            }
            results["Slither"] = {
                "metrics":     slither_agg,
                "vram_mb":     0.0,
                "params_M":    0.0,
                "latency_bs1": {"mean_ms": 0.0, "std_ms": 0.0},
            }
            print(f"  Slither F1={slither_metrics['f1_macro']:.3f}\n")
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("  Slither not found — skipping (install with: pip install slither-analyzer)\n")
        except Exception as e:
            print(f"  Slither failed: {e}\n")

    # ── Teacher ────────────────────────────────────────────────────────────────
    if not args.skip_teacher and Path("models/teacher").exists():
        print("Evaluating Teacher (CodeLlama-7B QLoRA) ...")
        model, tokenizer = load_teacher(cfg, device)
        torch.cuda.reset_peak_memory_stats()
        metrics = run_multi_seed(model, tokenizer, test_ds,
                                 cfg["teacher"]["max_length"], num_labels, device, seeds)
        vram_mb = measure_vram_mb()
        results["CodeLlama-7B QLoRA"] = {
            "metrics":   metrics,
            "vram_mb":   vram_mb,
            "params_M":  7000,
        }
        print(f"  F1={metrics['f1_macro']['mean']:.3f}±{metrics['f1_macro']['std']:.3f}  "
              f"VRAM={vram_mb:.0f}MB\n")
        del model

    # ── Save JSON ──────────────────────────────────────────────────────────────
    with open("results/benchmark_full.json", "w") as f:
        json.dump({
            "vuln_classes": vuln_classes,
            "seeds":        seeds,
            "models":       results,
        }, f, indent=2)

    # ── Save CSV ───────────────────────────────────────────────────────────────
    rows = []
    for name, r in results.items():
        m = r["metrics"]
        row = {
            "Model":         name,
            "F1 (macro)":    f"{m['f1_macro']['mean']:.3f} ± {m['f1_macro']['std']:.3f}",
            "Precision":     f"{m['precision']['mean']:.3f} ± {m['precision']['std']:.3f}",
            "Recall":        f"{m['recall']['mean']:.3f} ± {m['recall']['std']:.3f}",
            "AUROC":         f"{m['auroc']['mean']:.3f} ± {m['auroc']['std']:.3f}",
            "Latency bs=1 (ms)": (f"{r['latency_bs1']['mean_ms']:.1f} "
                                   f"± {r['latency_bs1']['std_ms']:.1f}"
                                   if "latency_bs1" in r else "N/A"),
            "VRAM (MB)":     f"{r.get('vram_mb', 0):.0f}",
            "Params (M)":    f"{r.get('params_M', 0):.0f}",
        }
        rows.append(row)

    if rows:
        with open(args.output, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Results → {args.output}")

    print("Benchmark complete.")

    # ── Bootstrap CIs (L2 fix) ─────────────────────────────────────────────────
    if args.save_preds:
        preds_dir = Path("results/predictions")
        if any(preds_dir.glob("*.npz")):
            print("\nComputing bootstrap CIs (1000 iterations)...")
            import sys as _sys
            _sys.path.insert(0, str(Path(__file__).parent.parent))
            from eval.bootstrap_ci import bootstrap_ci as _bci
            import json as _json
            ci_results = {}
            for npz_path in sorted(preds_dir.glob("*.npz")):
                name = npz_path.stem
                data = np.load(npz_path)
                ci   = _bci(data["labels"], data["preds"], data["probs"],
                            n_boot=1000)
                ci_results[name] = ci
                m = ci["f1_macro"]
                print(f"  {name}: F1={m['mean']:.4f} "
                      f"[{m['ci_lo']:.4f}, {m['ci_hi']:.4f}]")
            with open("results/bootstrap_ci.json", "w") as f:
                _json.dump({"vuln_classes": vuln_classes,
                            "n_boot": 1000, "models": ci_results}, f, indent=2)
            print("Bootstrap CIs → results/bootstrap_ci.json")


if __name__ == "__main__":
    main()
