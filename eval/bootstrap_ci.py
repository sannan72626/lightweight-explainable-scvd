"""
Bootstrap confidence intervals for all F1 metrics.

Loads per-sample predictions saved by benchmark.py and computes 95% bootstrap
CIs (1000 iterations, percentile method) for macro-F1, per-class F1, precision,
recall, and AUROC.

Resolves reviewer concern L2: "variance estimates are insufficient — provide
proper confidence intervals on test-set performance."

Usage:
    python eval/bootstrap_ci.py --config train/config.yaml
Output:
    results/bootstrap_ci.json
    results/bootstrap_ci_table.csv
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def bootstrap_ci(labels, preds, probs, n_boot=1000, ci=0.95, seed=42):
    rng = np.random.RandomState(seed)
    n = len(labels)
    alpha = (1 - ci) / 2

    metrics = {"f1_macro": [], "precision": [], "recall": [], "auroc": [],
               "per_class_f1": []}

    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        y_true = labels[idx]
        y_pred = preds[idx]
        y_prob = probs[idx]

        metrics["f1_macro"].append(
            f1_score(y_true, y_pred, average="macro", zero_division=0))
        metrics["precision"].append(
            precision_score(y_true, y_pred, average="macro", zero_division=0))
        metrics["recall"].append(
            recall_score(y_true, y_pred, average="macro", zero_division=0))
        try:
            metrics["auroc"].append(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
        except ValueError:
            metrics["auroc"].append(float("nan"))
        metrics["per_class_f1"].append(
            f1_score(y_true, y_pred, average=None, zero_division=0).tolist())

    result = {}
    for k in ["f1_macro", "precision", "recall", "auroc"]:
        arr = np.array([v for v in metrics[k] if not np.isnan(v)])
        result[k] = {
            "mean":   float(np.mean(arr)),
            "ci_lo":  float(np.percentile(arr, 100 * alpha)),
            "ci_hi":  float(np.percentile(arr, 100 * (1 - alpha))),
            "std":    float(np.std(arr)),
        }
    # Per-class F1 CI
    pcf = np.array(metrics["per_class_f1"])   # (n_boot, n_classes)
    result["per_class_f1"] = {
        "mean":   np.mean(pcf, axis=0).tolist(),
        "ci_lo":  np.percentile(pcf, 100 * alpha, axis=0).tolist(),
        "ci_hi":  np.percentile(pcf, 100 * (1 - alpha), axis=0).tolist(),
        "std":    np.std(pcf, axis=0).tolist(),
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",    default="train/config.yaml")
    parser.add_argument("--preds_dir", default="results/predictions",
                        help="Directory with per-model *_preds.npz files")
    parser.add_argument("--n_boot",    type=int, default=1000)
    parser.add_argument("--output",    default="results/bootstrap_ci.json")
    args = parser.parse_args()

    cfg          = yaml.safe_load(open(args.config))
    vuln_classes = cfg["vuln_classes"]
    preds_dir    = Path(args.preds_dir)
    out_path     = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not preds_dir.exists():
        print(f"ERROR: predictions directory not found: {preds_dir}")
        print("Run eval/benchmark.py with --save_preds first.")
        return

    all_results = {}
    npz_files = sorted(preds_dir.glob("*.npz"))
    if not npz_files:
        print(f"No .npz prediction files found in {preds_dir}")
        return

    for npz_path in npz_files:
        model_name = npz_path.stem
        print(f"Bootstrapping {model_name} ({args.n_boot} iterations)...")
        data   = np.load(npz_path)
        labels = data["labels"]
        preds  = data["preds"]
        probs  = data["probs"]

        ci_result = bootstrap_ci(labels, preds, probs, n_boot=args.n_boot)
        all_results[model_name] = ci_result

        m = ci_result["f1_macro"]
        print(f"  F1 macro = {m['mean']:.4f} "
              f"[{m['ci_lo']:.4f}, {m['ci_hi']:.4f}] (95% CI)")

    with open(out_path, "w") as f:
        json.dump({"vuln_classes": vuln_classes, "n_boot": args.n_boot,
                   "models": all_results}, f, indent=2)
    print(f"\nResults → {out_path}")

    # CSV summary
    csv_path = out_path.with_suffix("").as_posix() + "_table.csv"
    rows = []
    for name, r in all_results.items():
        row = {"Model": name}
        for k in ["f1_macro", "precision", "recall", "auroc"]:
            m = r[k]
            row[f"{k} mean"] = f"{m['mean']:.4f}"
            row[f"{k} 95% CI"] = f"[{m['ci_lo']:.4f}, {m['ci_hi']:.4f}]"
        rows.append(row)
    if rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Table   → {csv_path}")


if __name__ == "__main__":
    main()
