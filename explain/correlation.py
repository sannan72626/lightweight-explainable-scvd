"""
Spearman rank correlation between attention weights and IG attributions.

ACCEPTANCE CRITERION:
  ρ ≥ 0.70 → attention is a valid fast proxy for IG; both shown in paper.
  ρ < 0.70 → attention maps MUST NOT be presented as explanations; remove from paper.

Reads outputs produced by attention_viz.py and integrated_gradients.py.
Both scripts must be run first with the same set of contracts.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def load_attention(summary_path: str) -> dict[str, dict]:
    """Load attention_summary.json → {sha: {tokens, attn_weights}}"""
    data = json.load(open(summary_path))
    return {item["contract_sha"]: item for item in data}


def load_ig(ig_dir: Path) -> dict[str, dict]:
    """Load individual IG JSON files from results/ig_attributions/"""
    result = {}
    for p in ig_dir.glob("*.json"):
        d = json.load(open(p))
        result[d["contract_sha"]] = d
    return result


def align_tokens(attn_tokens: list[str], ig_tokens: list[str],
                 attn_weights: list[float], ig_attrs: list[float]):
    """
    Attention and IG may have different sequence lengths due to padding differences.
    Align by taking the minimum common length (both truncated to max_length,
    but attention_viz may include padding tokens).
    """
    min_len = min(len(attn_tokens), len(ig_tokens))
    return (
        np.array(attn_weights[:min_len]),
        np.array(ig_attrs[:min_len]),
    )


def compute_correlation(attn_data: dict, ig_data: dict) -> dict:
    common_shas = set(attn_data.keys()) & set(ig_data.keys())
    if not common_shas:
        raise ValueError(
            "No overlapping contracts between attention_summary.json and "
            "ig_attributions/. Run both scripts with the same --n_samples and --data."
        )

    per_sample_rho = []
    all_attn, all_ig = [], []

    for sha in sorted(common_shas):
        a = attn_data[sha]
        g = ig_data[sha]

        attn_w, ig_a = align_tokens(
            a["tokens"], g["tokens"],
            a["attn_weights"], g["ig_attributions"]
        )

        if len(attn_w) < 5:
            continue   # too short for meaningful correlation

        rho, p = spearmanr(attn_w, ig_a)
        if not np.isnan(rho):
            per_sample_rho.append(rho)
            all_attn.extend(attn_w.tolist())
            all_ig.extend(ig_a.tolist())

    # Per-sample mean ± std
    rho_arr = np.array(per_sample_rho)
    mean_rho, std_rho = rho_arr.mean(), rho_arr.std()

    # Corpus-level: pool all token attributions
    corpus_rho, corpus_p = spearmanr(all_attn, all_ig)

    return {
        "n_contracts":    len(per_sample_rho),
        "mean_rho":       float(mean_rho),
        "std_rho":        float(std_rho),
        "corpus_rho":     float(corpus_rho),
        "corpus_p":       float(corpus_p),
        "threshold":      0.70,
        "per_sample_pass": float((rho_arr >= 0.70).mean()),
    }


def print_report(result: dict):
    threshold = result["threshold"]
    corpus_rho = result["corpus_rho"]
    status = "PASS ✓" if corpus_rho >= threshold else "FAIL ✗"

    print("\n" + "=" * 55)
    print("Attention ↔ IG Spearman Correlation Report")
    print("=" * 55)
    print(f"  Contracts evaluated : {result['n_contracts']}")
    print(f"  Per-sample ρ        : {result['mean_rho']:.3f} ± {result['std_rho']:.3f}")
    print(f"  Corpus-level ρ      : {result['corpus_rho']:.3f}  (p={result['corpus_p']:.4f})")
    print(f"  Threshold           : ρ ≥ {threshold}")
    print(f"  Result              : {status}")
    print(f"  Per-sample pass rate: {result['per_sample_pass']:.1%}")
    print("=" * 55)

    if corpus_rho < threshold:
        print(
            "\n  ACTION REQUIRED: ρ < 0.70\n"
            "  Attention maps are NOT sufficiently faithful to IG in this model.\n"
            "  Do NOT present attention maps as explanations in the paper.\n"
            "  Options:\n"
            "    1. Use only IG attributions for paper figures.\n"
            "    2. Re-train student with attention regularisation.\n"
            "    3. Investigate if a specific vulnerability class drives low ρ.\n"
        )
    else:
        print(
            "\n  Attention is a valid fast proxy for IG.\n"
            "  Both can be shown side-by-side in paper figures.\n"
            "  Report corpus ρ as a metric in the explainability section.\n"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attn_summary", default="results/attention_summary.json")
    parser.add_argument("--ig_dir",       default="results/ig_attributions")
    parser.add_argument("--output",       default="results/correlation_report.json")
    args = parser.parse_args()

    print("Loading attention data ...")
    attn_data = load_attention(args.attn_summary)
    print(f"  {len(attn_data)} contracts with attention weights")

    print("Loading IG data ...")
    ig_data = load_ig(Path(args.ig_dir))
    print(f"  {len(ig_data)} contracts with IG attributions")

    result = compute_correlation(attn_data, ig_data)
    print_report(result)

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nReport saved → {args.output}")


if __name__ == "__main__":
    main()
