"""
Attention weight extraction and heatmap visualisation.

METHODOLOGICAL NOTE (Jain & Wallace, 2019):
  Attention weights are NOT guaranteed to faithfully reflect model reasoning.
  This module produces HEURISTIC visualisations only.
  Faithfulness is validated separately in integrated_gradients.py via Spearman
  rank correlation (ρ ≥ 0.70 acceptance threshold).

Outputs saved to results/attention_heatmaps/<contract_sha>.{png,json}
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from datasets import load_from_disk
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


VULN_CLASSES = None   # loaded from config at runtime


def load_model(model_dir: str, num_labels: int, device):
    import json as _json
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        num_labels=num_labels,
        output_attentions=True,
    ).to(device).eval()
    # Try local tokenizer first; fall back to HF hub id from config._name_or_path.
    # CodeT5-small saves BPE files locally but AutoTokenizer resolves to T5Tokenizer
    # (which needs spiece.model) — the HF hub copy has the correct tokenizer_class.
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    except OSError:
        cfg_path = Path(model_dir) / "config.json"
        hf_id = _json.loads(cfg_path.read_text()).get("_name_or_path", model_dir)
        tokenizer = AutoTokenizer.from_pretrained(hf_id, use_fast=False)
    return model, tokenizer


def get_attention_weights(model, tokenizer, contract_code: str,
                          max_length: int, device) -> tuple[np.ndarray, list[str]]:
    """
    Returns:
        token_importance: [seq_len] mean attention received per token (last layer)
        tokens: list of decoded token strings
    """
    enc = tokenizer(
        contract_code,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=False,
    ).to(device)

    with torch.no_grad():
        out = model(**enc, output_attentions=True)

    # T5/CodeT5 (encoder-decoder) → encoder_attentions; BERT/DistilBERT → attentions
    attn_tuple = (out.encoder_attentions if hasattr(out, "encoder_attentions") and out.encoder_attentions is not None
                  else out.attentions)
    last_layer_attn = attn_tuple[-1].squeeze(0)          # [heads, seq, seq]
    avg_attn        = last_layer_attn.mean(dim=0).cpu()      # [seq, seq]
    token_importance = avg_attn.mean(dim=0).numpy()          # [seq] — mean received

    token_ids = enc["input_ids"].squeeze(0).tolist()
    tokens    = tokenizer.convert_ids_to_tokens(token_ids)

    # Predicted class
    pred_idx   = out.logits.argmax(dim=-1).item()
    confidence = torch.softmax(out.logits, dim=-1).squeeze()[pred_idx].item()

    return token_importance, tokens, pred_idx, confidence


def plot_heatmap(token_importance: np.ndarray, tokens: list[str],
                 pred_class: str, confidence: float,
                 save_path: Path, top_k: int = 30):
    # Show top-k most attended tokens
    top_idx  = np.argsort(token_importance)[-top_k:][::-1]
    top_tok  = [tokens[i] for i in top_idx]
    top_imp  = token_importance[top_idx]

    fig, ax = plt.subplots(figsize=(12, 4))
    bars = ax.barh(range(len(top_tok)), top_imp, color="steelblue", alpha=0.8)
    ax.set_yticks(range(len(top_tok)))
    ax.set_yticklabels(top_tok, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Mean attention received (last layer)")
    ax.set_title(
        f"Attention heatmap — Predicted: {pred_class} "
        f"(conf={confidence:.1%})\n"
        "[Heuristic only — validated by Integrated Gradients, see correlation.py]",
        fontsize=10,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def process_contract(contract_code: str, model, tokenizer,
                     cfg: dict, device, out_dir: Path) -> dict:
    max_length   = cfg["student_codet5"]["max_length"]
    vuln_classes = cfg["vuln_classes"]

    token_imp, tokens, pred_idx, conf = get_attention_weights(
        model, tokenizer, contract_code, max_length, device
    )
    pred_class = vuln_classes[pred_idx]
    sha = hashlib.sha256(contract_code.encode()).hexdigest()[:12]

    # Save heatmap image
    img_path = out_dir / f"{sha}.png"
    plot_heatmap(token_imp, tokens, pred_class, conf, img_path)

    # Save raw data for correlation.py
    data = {
        "contract_sha":  sha,
        "pred_class":    pred_class,
        "confidence":    conf,
        "tokens":        tokens,
        "attn_weights":  token_imp.tolist(),
    }
    json_path = out_dir / f"{sha}.json"
    with open(json_path, "w") as f:
        json.dump(data, f)

    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",    default="train/config.yaml")
    parser.add_argument("--model",     default="models/student/codet5")
    parser.add_argument("--data",      default="data/splits_clean/test")
    parser.add_argument("--n_samples", type=int, default=100,
                        help="Number of contracts to visualise (subset of test set)")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    assert cfg["num_labels"] == len(cfg["vuln_classes"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model(args.model, cfg["num_labels"], device)

    out_dir = Path("results/attention_heatmaps")
    out_dir.mkdir(parents=True, exist_ok=True)

    test_ds = load_from_disk(args.data)
    n = min(args.n_samples, len(test_ds))
    print(f"Processing {n} contracts ...")

    summary = []
    for i in tqdm(range(n)):
        result = process_contract(
            test_ds[i]["source"], model, tokenizer, cfg, device, out_dir
        )
        summary.append(result)

    with open("results/attention_summary.json", "w") as f:
        json.dump(summary, f)

    print(f"\nSaved {n} heatmaps → {out_dir}/")
    print("Run explain/correlation.py to compute Spearman ρ vs IG attributions.")


if __name__ == "__main__":
    main()
