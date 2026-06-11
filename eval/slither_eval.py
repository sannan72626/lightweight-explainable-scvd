"""
Slither static-analysis baseline evaluation.

Runs Slither on every contract in the test split, maps detector names
to our 6-class scheme, and computes macro-F1 / per-class F1 vs ground truth.

Detector → class mapping (conservative: first match wins):
  reentrancy-*              → 1  Reentrancy
  tautology / integer-*     → 2  IntegerOverflow
  access-control / suicidal → 3  AccessControl
  timestamp                 → 4  TimestampDependence
  unchecked-* / low-level   → 5  UncheckedCall
  (nothing fired)           → 0  Clean

Handles old pragma versions via --solc-remaps / pragma override so
contracts targeting 0.4.x/0.5.x still run under solc 0.8.35.

Output:
  results/slither_preds.json   – per-contract predictions
  results/slither_metrics.json – F1, precision, recall, per-class
"""

import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml
from datasets import load_from_disk
from sklearn.metrics import (classification_report, f1_score,
                             precision_score, recall_score)
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

DETECTOR_MAP = [
    ("reentrancy",          1),
    ("integer-overflow",    2),
    ("integer-underflow",   2),
    ("tautology",           2),
    ("weak-prng",           2),
    ("access-control",      3),
    ("suicidal",            3),
    ("unprotected-upgrade", 3),
    ("tx-origin",           3),
    ("timestamp",           4),
    ("unchecked-lowlevel",  5),
    ("unchecked-send",      5),
    ("unchecked-transfer",  5),
    ("unchecked",           5),
    ("low-level-calls",     5),
]

PRAGMA_RE = re.compile(
    r'pragma\s+solidity\s+[^\d]*(\d+)\.(\d+)',
    re.IGNORECASE
)

# Installed solc versions mapped from minor version
SOLC_MAP = {
    4: "0.4.26",
    5: "0.5.17",
    6: "0.6.12",
    7: "0.7.6",
}


def _pick_solc(source: str) -> str:
    """Return the best installed solc binary path for this contract's pragma."""
    m = PRAGMA_RE.search(source)
    if m:
        minor = int(m.group(2))
        if minor in SOLC_MAP:
            # solc-select stores binaries here
            home = Path.home()
            candidate = home / ".solc-select" / "artifacts" / \
                        f"solc-{SOLC_MAP[minor]}" / f"solc-{SOLC_MAP[minor]}"
            if candidate.exists():
                return str(candidate)
    # Fall back to system solc
    return "solc"


def run_slither(source: str, timeout: int = 20) -> tuple[int, list[str]]:
    """
    Return (predicted_class_idx, list_of_detectors_fired).
    Returns (0, []) on timeout or parse error.
    """
    solc_bin = _pick_solc(source)

    with tempfile.NamedTemporaryFile(suffix=".sol", mode="w",
                                     delete=False) as f:
        f.write(source)   # no pragma patching — use version-correct solc
        tmp = f.name

    try:
        result = subprocess.run(
            [
                "slither", tmp,
                "--json", "-",
                "--disable-color",
                "--solc", solc_bin,
                "--solc-disable-warnings",
                "--exclude-optimization",
                "--exclude-informational",
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = result.stdout.strip()
        if not output:
            return 0, []

        data = json.loads(output)
        detectors_fired = []
        for d in data.get("results", {}).get("detectors", []):
            check = d.get("check", "").lower()
            detectors_fired.append(check)

        # First-match priority ordering
        pred = 0
        for key, cls_idx in DETECTOR_MAP:
            if any(key in det for det in detectors_fired):
                pred = cls_idx
                break

        return pred, detectors_fired

    except subprocess.TimeoutExpired:
        return 0, ["__timeout__"]
    except (json.JSONDecodeError, KeyError, Exception):
        return 0, ["__error__"]
    finally:
        Path(tmp).unlink(missing_ok=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  default="train/config.yaml")
    parser.add_argument("--data",    default="data/splits_clean/test")
    parser.add_argument("--timeout", type=int, default=20)
    parser.add_argument("--limit",   type=int, default=None,
                        help="Evaluate only first N contracts (for quick tests)")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    vuln_classes = cfg["vuln_classes"]

    test_ds = load_from_disk(args.data)
    if args.limit:
        test_ds = test_ds.select(range(args.limit))
    n = len(test_ds)
    print(f"Evaluating Slither on {n} contracts "
          f"(timeout={args.timeout}s per contract)...")
    print(f"Estimated time: {n * (args.timeout * 0.15):.0f}–"
          f"{n * (args.timeout * 0.5):.0f}s "
          f"({n * (args.timeout * 0.15)/60:.0f}–"
          f"{n * (args.timeout * 0.5)/60:.0f} min)\n")

    preds, labels, records = [], [], []
    timeouts = errors = 0
    t0_total = time.time()

    for i, item in enumerate(tqdm(test_ds, desc="Slither")):
        t0 = time.time()
        pred, fired = run_slither(item["source"], timeout=args.timeout)
        elapsed = time.time() - t0

        if "__timeout__" in fired:
            timeouts += 1
        if "__error__" in fired:
            errors += 1

        preds.append(pred)
        labels.append(item["label"])
        records.append({
            "idx":       i,
            "true":      item["label"],
            "pred":      pred,
            "detectors": fired,
            "elapsed_s": round(elapsed, 2),
        })

        if (i + 1) % 100 == 0:
            so_far_f1 = f1_score(labels, preds, average="macro",
                                 zero_division=0)
            elapsed_total = time.time() - t0_total
            remaining = (n - i - 1) * (elapsed_total / (i + 1))
            print(f"  [{i+1}/{n}]  F1={so_far_f1:.4f}  "
                  f"timeouts={timeouts}  errors={errors}  "
                  f"ETA={remaining/60:.1f}min")

    preds  = np.array(preds)
    labels = np.array(labels)

    f1    = f1_score(labels, preds, average="macro",    zero_division=0)
    prec  = precision_score(labels, preds, average="macro", zero_division=0)
    rec   = recall_score(labels, preds, average="macro", zero_division=0)
    pcf   = f1_score(labels, preds, average=None, zero_division=0).tolist()

    total_time = time.time() - t0_total
    print(f"\n{'='*60}")
    print(f"Slither evaluation complete — {n} contracts in "
          f"{total_time/60:.1f} min")
    print(f"  Macro-F1  : {f1:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  Timeouts  : {timeouts} ({100*timeouts/n:.1f}%)")
    print(f"  Errors    : {errors} ({100*errors/n:.1f}%)")
    print()
    pcf_full = f1_score(labels, preds, average=None,
                        labels=list(range(len(vuln_classes))),
                        zero_division=0).tolist()
    print("Per-class F1:")
    for cls_name, cls_f1 in zip(vuln_classes, pcf_full):
        print(f"  {cls_name:22s}: {cls_f1:.4f}")
    print(f"{'='*60}")

    report = classification_report(
        labels, preds,
        labels=list(range(len(vuln_classes))),
        target_names=vuln_classes,
        zero_division=0
    )
    print("\nFull classification report:")
    print(report)

    Path("results").mkdir(exist_ok=True)

    with open("results/slither_preds.json", "w") as f:
        json.dump(records, f, indent=2)

    # pcf may have fewer entries than vuln_classes if some classes never appear
    pcf_full = f1_score(labels, preds, average=None, labels=list(range(len(vuln_classes))),
                        zero_division=0).tolist()
    metrics = {
        "n_contracts":   n,
        "f1_macro":      f1,
        "precision":     prec,
        "recall":        rec,
        "per_class_f1":  {vuln_classes[i]: pcf_full[i] for i in range(len(vuln_classes))},
        "timeouts":      timeouts,
        "errors":        errors,
        "total_time_s":  round(total_time, 1),
        "vuln_classes":  vuln_classes,
    }
    with open("results/slither_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nResults saved:")
    print(f"  results/slither_preds.json")
    print(f"  results/slither_metrics.json")

    # Save .npz for bootstrap CI compatibility
    np.savez("results/predictions/Slither.npz",
             labels=labels, preds=preds,
             probs=np.eye(len(vuln_classes))[preds])
    print(f"  results/predictions/Slither.npz")


if __name__ == "__main__":
    main()
