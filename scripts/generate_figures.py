"""
Generate all paper figures from saved results.

Figures produced:
  1. results/fig_benchmark_bar.png   — F1/latency/VRAM comparison across models
  2. results/fig_ablation_temp.png   — KD temperature sensitivity curve
  3. results/fig_ig_heatmap.png      — Example IG attribution heatmap
  4. results/fig_attention_heatmap.png — Example attention heatmap (side-by-side with IG)
  5. results/fig_cross_chain.png     — Cross-chain F1 bar chart
  6. results/fig_tps_curve.png       — PureChain TPS degradation curve
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)


# ── Figure 1: benchmark comparison ───────────────────────────────────────────

def fig_benchmark():
    bench_path = RESULTS / "benchmark_full.json"
    if not bench_path.exists():
        print("  SKIP fig_benchmark: benchmark_full.json not found")
        return

    data   = json.load(open(bench_path))
    models = list(data["models"].keys())
    f1s    = [data["models"][m]["metrics"]["f1_macro"]["mean"] for m in models]
    stds   = [data["models"][m]["metrics"]["f1_macro"]["std"]  for m in models]

    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(models))
    bars = ax.bar(x, f1s, yerr=stds, capsize=4, color="steelblue", alpha=0.85)
    ax.axhline(0.85, color="red", linestyle="--", linewidth=1,
               label="Target F1 ≥ 0.85")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison — Macro F1 (mean ± std, 3 seeds)")
    ax.legend()
    plt.tight_layout()
    out = RESULTS / "fig_benchmark_bar.png"
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"  Saved {out}")


# ── Figure 2: KD temperature ablation ────────────────────────────────────────

def fig_kd_temperature():
    abl_path = RESULTS / "ablation_results.json"
    if not abl_path.exists():
        print("  SKIP fig_ablation_temp: ablation_results.json not found")
        return

    data = json.load(open(abl_path))
    kd   = data.get("kd_temperature", {})
    if not kd:
        print("  SKIP fig_ablation_temp: kd_temperature ablation not run")
        return

    temps, means, stds = [], [], []
    for key, val in sorted(kd.items()):
        if val is not None:
            temps.append(val["temperature"])
            means.append(val["f1_macro"]["mean"])
            stds.append(val["f1_macro"]["std"])

    if not temps:
        print("  SKIP fig_ablation_temp: no completed temperature runs")
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(temps, means, yerr=stds, marker="o", capsize=4,
                color="steelblue", linewidth=2, markersize=7)
    ax.axvline(4, color="red", linestyle="--", linewidth=1, label="T=4 (selected)")
    ax.set_xlabel("KD Temperature T")
    ax.set_ylabel("Student Macro F1")
    ax.set_title("KD Temperature Sensitivity (CodeT5-small)")
    ax.set_xticks(temps)
    ax.legend()
    plt.tight_layout()
    out = RESULTS / "fig_ablation_temp.png"
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"  Saved {out}")


# ── Figure 3+4: IG + attention side-by-side ───────────────────────────────────

def fig_dual_attribution():
    attn_summary = RESULTS / "attention_summary.json"
    ig_dir       = RESULTS / "ig_attributions"

    if not attn_summary.exists() or not ig_dir.exists():
        print("  SKIP fig attribution: run attention_viz.py and integrated_gradients.py first")
        return

    # Pick first contract that appears in both
    attn_data = {d["contract_sha"]: d for d in json.load(open(attn_summary))}
    found = None
    for p in sorted(ig_dir.glob("*.json")):
        ig  = json.load(open(p))
        sha = ig["contract_sha"]
        if sha in attn_data:
            found = (attn_data[sha], ig)
            break

    if not found:
        print("  SKIP fig attribution: no overlapping contracts found")
        return

    attn, ig = found
    n = min(len(attn["tokens"]), len(ig["tokens"]), 40)   # top 40 tokens
    tokens     = attn["tokens"][:n]
    attn_w     = np.array(attn["attn_weights"][:n])
    ig_a       = np.array(ig["ig_attributions"][:n])
    ig_a_norm  = (ig_a - ig_a.min()) / (ig_a.max() - ig_a.min() + 1e-8)
    attn_norm  = (attn_w - attn_w.min()) / (attn_w.max() - attn_w.min() + 1e-8)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, vals, title, color in [
        (axes[0], attn_norm, "Attention (heuristic proxy)", "steelblue"),
        (axes[1], ig_a_norm, "Integrated Gradients (ground truth)", "darkorange"),
    ]:
        ax.barh(range(n), vals, color=color, alpha=0.8)
        ax.set_yticks(range(n))
        ax.set_yticklabels(tokens, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("Normalised attribution")
        ax.set_title(title, fontsize=10)

    fig.suptitle(
        f"Dual attribution — {attn['pred_class']} "
        f"(Spearman ρ validated in correlation.py)",
        fontsize=11
    )
    plt.tight_layout()
    out = RESULTS / "fig_dual_attribution.png"
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"  Saved {out}")


# ── Figure 5: cross-chain F1 ──────────────────────────────────────────────────

def fig_cross_chain():
    abl_path = RESULTS / "ablation_results.json"
    if not abl_path.exists():
        print("  SKIP fig_cross_chain: ablation_results.json not found")
        return

    data = json.load(open(abl_path))
    cc   = data.get("cross_chain", {})
    if not cc:
        print("  SKIP fig_cross_chain: cross_chain ablation not run")
        return

    labels = ["Main Test Set\n(Eth + BSC)", "Polygon-only\n(held-out)"]
    means  = [cc["main_test_f1"]["mean"], cc["polygon_f1"]["mean"]]
    stds   = [cc["main_test_f1"]["std"],  cc["polygon_f1"]["std"]]
    colors = ["steelblue", "darkorange"]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, means, yerr=stds, capsize=5,
                  color=colors, alpha=0.85)
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("Cross-chain Generalization (CodeT5-small)")
    drop = cc.get("f1_drop", 0)
    ax.annotate(f"ΔF1 = {drop:.3f}", xy=(0.5, 0.05),
                xycoords="axes fraction", ha="center",
                fontsize=10, color="red")
    plt.tight_layout()
    out = RESULTS / "fig_cross_chain.png"
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"  Saved {out}")


# ── Figure 6: PureChain TPS curve ────────────────────────────────────────────

def fig_tps_curve():
    perf_path = RESULTS / "purechain_performance.json"
    if not perf_path.exists():
        print("  SKIP fig_tps_curve: purechain_performance.json not found")
        return

    data = json.load(open(perf_path))
    tps_data = data.get("tps", {})
    if not tps_data:
        print("  SKIP fig_tps_curve: TPS data not found")
        return

    targets, achieved, latencies = [], [], []
    for target_str, result in sorted(tps_data.items(), key=lambda x: int(x[0])):
        if isinstance(result, dict):
            targets.append(int(target_str))
            achieved.append(result.get("achieved_tps") or result.get("tps") or 0)
            latencies.append(result.get("avg_latency_ms") or result.get("mean_ms") or 0)

    if not targets:
        return

    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax2 = ax1.twinx()

    ax1.plot(targets, achieved,  "o-", color="steelblue",  label="Achieved TPS")
    ax2.plot(targets, latencies, "s--", color="darkorange", label="Avg latency (ms)")
    ax1.set_xlabel("Target TPS (req/s)")
    ax1.set_ylabel("Achieved TPS", color="steelblue")
    ax2.set_ylabel("Avg latency (ms)", color="darkorange")
    ax1.set_title("PureChain TPS Degradation Curve\n"
                  "(ceiling = hardware ML inference limit, not PureChain limit)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    plt.tight_layout()
    out = RESULTS / "fig_tps_curve.png"
    plt.savefig(out, dpi=200)
    plt.close()
    print(f"  Saved {out}")


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating figures ...")
    fig_benchmark()
    fig_kd_temperature()
    fig_dual_attribution()
    fig_cross_chain()
    fig_tps_curve()
    print("\nDone. Check results/ for .png files.")
