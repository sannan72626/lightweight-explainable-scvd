"""
High-resolution Integrated Gradients for paper figures.

Runs 200-step LayerIG on 10 representative contracts (2 per rare class:
Reentrancy, TimestampDependence, UncheckedCall, AccessControl + 1 Clean + 1
IntegerOverflow) and saves per-token attribution bar charts + JSON.

Use these outputs in the paper instead of the 100-step ig_attributions/ files.

Output: results/ig_highres/<sha>_{contract}.{json,png}
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from datasets import load_from_disk
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from explain.integrated_gradients import get_ig_attributions, get_word_embeddings


SHOWCASE_CLASSES = {
    0: 1,   # Clean           – 1 example
    1: 2,   # Reentrancy      – 2 examples (weak class)
    2: 1,   # IntegerOverflow – 1 example
    3: 2,   # AccessControl   – 2 examples
    4: 2,   # TimestampDep.   – 2 examples (weakest class)
    5: 2,   # UncheckedCall   – 2 examples
}


def select_contracts(test_ds, vuln_classes: list[str]) -> list[dict]:
    """Pick showcase contracts: prefer high-confidence examples per class."""
    by_class: dict[int, list] = {c: [] for c in SHOWCASE_CLASSES}
    for item in test_ds:
        lbl = item["label"]
        if lbl in by_class:
            by_class[lbl].append(item)

    selected = []
    for cls_idx, n_wanted in SHOWCASE_CLASSES.items():
        pool = by_class[cls_idx]
        chosen = pool[:n_wanted]          # first N (dataset is shuffled)
        for item in chosen:
            selected.append({
                "source": item["source"],
                "true_label": cls_idx,
                "class_name": vuln_classes[cls_idx],
            })
    return selected


def plot_attribution(tokens, attrs, pred_class, true_class, confidence,
                     sha, save_path, top_k=30):
    top_idx = np.argsort(np.abs(attrs))[-top_k:][::-1]
    top_tok = [tokens[i] for i in top_idx]
    top_val = attrs[top_idx]

    colours = ["#d62728" if v < 0 else "#1f77b4" for v in top_val]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.barh(range(len(top_tok)), top_val, color=colours, alpha=0.85)
    ax.set_yticks(range(len(top_tok)))
    ax.set_yticklabels(top_tok, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.6)
    ax.set_xlabel("Integrated Gradients attribution (summed over embedding dim)")
    ax.set_title(
        f"IG Attribution — Predicted: {pred_class}  True: {true_class}  "
        f"Conf: {confidence:.1%}\n"
        f"[Blue = positive attribution, Red = negative | 200 integration steps]",
        fontsize=9,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  default="train/config.yaml")
    parser.add_argument("--model",   default="models/student/codet5")
    parser.add_argument("--data",    default="data/splits_clean/test")
    parser.add_argument("--n_steps", type=int, default=200)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    vuln_classes = cfg["vuln_classes"]
    max_length   = cfg["student_codet5"]["max_length"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  n_steps={args.n_steps}")

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=cfg["num_labels"]
    ).to(device).eval()
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    except OSError:
        import json as _json
        hf_id = _json.loads((Path(args.model) / "config.json").read_text()).get(
            "_name_or_path", args.model)
        tokenizer = AutoTokenizer.from_pretrained(hf_id, use_fast=False)

    test_ds  = load_from_disk(args.data)
    contracts = select_contracts(test_ds, vuln_classes)
    print(f"Selected {len(contracts)} showcase contracts.")

    out_dir = Path("results/ig_highres")
    out_dir.mkdir(parents=True, exist_ok=True)

    high_delta = 0
    for item in contracts:
        code      = item["source"]
        true_lbl  = item["true_label"]
        cls_name  = item["class_name"]
        sha       = hashlib.sha256(code.encode()).hexdigest()[:12]

        print(f"  [{cls_name}] sha={sha} ...")
        result = get_ig_attributions(
            model, tokenizer, code,
            max_length=max_length,
            device=device,
            n_steps=args.n_steps,
            baseline_mode="zero",
        )
        result["true_label_idx"]  = true_lbl
        result["true_class"]      = cls_name
        result["contract_sha"]    = sha

        if abs(result["convergence_delta"]) > 0.05:
            high_delta += 1
            print(f"    WARNING: delta={result['convergence_delta']:.4f}")

        json_path = out_dir / f"{sha}_{cls_name}.json"
        with open(json_path, "w") as f:
            json.dump(result, f)

        attrs  = np.array(result["ig_attributions"])
        tokens = result["tokens"]
        pred_class = vuln_classes[result["pred_class_idx"]]

        plot_attribution(
            tokens, attrs, pred_class, cls_name,
            result["confidence"], sha,
            out_dir / f"{sha}_{cls_name}.png",
        )

    print(f"\nDone. {len(contracts)} contracts, {high_delta} high-delta warnings.")
    print(f"Figures → {out_dir}/")

    summary = {
        "n_contracts": len(contracts),
        "n_steps":     args.n_steps,
        "high_delta":  high_delta,
    }
    with open("results/ig_highres_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
