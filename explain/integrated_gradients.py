"""
Integrated Gradients attribution for CodeT5-small vulnerability predictions.

APPROACH — LayerIntegratedGradients:
  T5ForSequenceClassification does not support inputs_embeds, so standard IG
  (which requires a continuous embedding-space forward pass) cannot be used.
  We use LayerIntegratedGradients instead: it takes discrete input_ids,
  internally hooks the embedding layer to build the interpolation path, and
  returns attributions w.r.t. the embedding layer outputs.

  This is fully equivalent mathematically (Sundararajan et al., 2017) and is
  the recommended Captum approach for models that don't expose inputs_embeds.

FIX #7 — baseline choice:
  Zero-id baseline (all zeros) is used as default.
  PAD-token id baseline is also available (--baseline pad).

  PAD-token rationale: conceptually cleaner (represents "absence of input").
  Zero-id baseline is equivalent to embedding of token_id=0 (varies by vocab).

ACCEPTANCE CRITERION:
  Spearman ρ (attention vs IG) ≥ 0.70 — evaluated in correlation.py.
  If ρ < 0.70, attention MUST NOT be presented as explanation in the paper.

Outputs saved to results/ig_attributions/<contract_sha>.json
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from captum.attr import LayerIntegratedGradients
from datasets import load_from_disk
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# ── attribution ───────────────────────────────────────────────────────────────

def get_word_embeddings(model) -> nn.Embedding:
    """Extract the token embedding layer regardless of model architecture."""
    # CodeT5 / T5 family — direct shared embeddings
    if hasattr(model, "shared"):
        return model.shared
    # T5ForSequenceClassification wraps T5Model as .transformer
    if hasattr(model, "transformer") and hasattr(model.transformer, "shared"):
        return model.transformer.shared
    if hasattr(model, "transformer") and hasattr(model.transformer, "encoder"):
        return model.transformer.encoder.embed_tokens
    # BERT / DistilBERT family
    if hasattr(model, "bert"):
        return model.bert.embeddings.word_embeddings
    if hasattr(model, "distilbert"):
        return model.distilbert.embeddings.word_embeddings
    # RoBERTa / LLaMA / generic
    if hasattr(model, "roberta"):
        return model.roberta.embeddings.word_embeddings
    if hasattr(model, "model"):
        if hasattr(model.model, "embed_tokens"):
            return model.model.embed_tokens
        if hasattr(model.model, "shared"):
            return model.model.shared
    raise AttributeError(
        f"Cannot locate embedding layer in {type(model).__name__}. "
        "Add a branch for this architecture in get_word_embeddings()."
    )


def get_ig_attributions(
    model,
    tokenizer,
    contract_code: str,
    max_length: int,
    device,
    n_steps: int = 50,
    baseline_mode: str = "zero",
) -> dict:
    """
    Returns:
        {
            "tokens":          list[str],
            "ig_attributions": list[float],   # one value per token
            "pred_class_idx":  int,
            "confidence":      float,
            "convergence_delta": float,
            "baseline_mode":   str,
        }

    Uses LayerIntegratedGradients — works with models (e.g. T5) that do not
    expose inputs_embeds. The embedding layer is used as the attribution target.

    baseline_mode:
        "zero" — all-zero token ids (id=0) as baseline
        "pad"  — PAD token id repeated as baseline (FIX #7)
    """
    enc = tokenizer(
        contract_code,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=False,
    ).to(device)

    input_ids      = enc["input_ids"]           # [1, seq_len]
    attention_mask = enc["attention_mask"]       # [1, seq_len]

    embed_layer = get_word_embeddings(model)

    # ── build baseline ids ────────────────────────────────────────────────────
    # T5ForSequenceClassification pools at the EOS token position; if the
    # baseline lacks an EOS token, the EOS mask is empty and the model crashes.
    # We preserve EOS positions from the actual input in the baseline so the
    # pooling still works throughout the integration path.
    if baseline_mode == "pad":
        pad_id   = tokenizer.pad_token_id or 0
        baseline = torch.full_like(input_ids, pad_id)
    else:
        baseline = torch.zeros_like(input_ids)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        baseline[input_ids == eos_id] = eos_id

    # ── predicted class ───────────────────────────────────────────────────────
    with torch.no_grad():
        out        = model(input_ids=input_ids, attention_mask=attention_mask)
        probs      = torch.softmax(out.logits, dim=-1).squeeze()
        pred_idx   = probs.argmax().item()
        confidence = probs[pred_idx].item()

    # ── Layer Integrated Gradients ────────────────────────────────────────────
    # Forward func receives input_ids and must return logits [batch, num_labels]
    def forward_func(ids):
        return model(input_ids=ids, attention_mask=attention_mask).logits

    lig = LayerIntegratedGradients(forward_func, embed_layer)

    attributions, delta = lig.attribute(
        inputs=input_ids,
        baselines=baseline,
        target=pred_idx,
        n_steps=n_steps,
        return_convergence_delta=True,
        internal_batch_size=min(8, n_steps),  # small batches avoid OOM on 8GB VRAM
    )
    # attributions: [1, seq_len, d_model] — sum across embedding dim → [seq_len]
    token_attributions = attributions.sum(dim=-1).squeeze(0).cpu().detach().numpy()

    delta_val = delta.mean().item()
    if abs(delta_val) > 0.05:
        print(f"  WARNING: IG convergence delta = {delta_val:.4f} "
              f"(threshold 0.05). Consider --n_steps 100 or 200.")

    token_ids = input_ids.squeeze(0).tolist()
    tokens    = tokenizer.convert_ids_to_tokens(token_ids)

    return {
        "tokens":            tokens,
        "ig_attributions":   token_attributions.tolist(),
        "pred_class_idx":    pred_idx,
        "confidence":        confidence,
        "convergence_delta": delta_val,
        "baseline_mode":     baseline_mode,
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",    default="train/config.yaml")
    parser.add_argument("--model",     default="models/student/codet5")
    parser.add_argument("--data",      default="data/splits_clean/test")
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--n_steps",   type=int, default=50,
                        help="IG integration steps. 50=fast; 100+ for publication.")
    parser.add_argument("--baseline",  default="zero", choices=["zero", "pad"],
                        help="FIX #7: zero=standard, pad=PAD-token embedding")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    assert cfg["num_labels"] == len(cfg["vuln_classes"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  baseline={args.baseline}  n_steps={args.n_steps}")

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=cfg["num_labels"],
    ).to(device).eval()
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    except OSError:
        import json as _json
        cfg_path = Path(args.model) / "config.json"
        hf_id = _json.loads(cfg_path.read_text()).get("_name_or_path", args.model)
        tokenizer = AutoTokenizer.from_pretrained(hf_id, use_fast=False)

    out_dir = Path("results/ig_attributions")
    out_dir.mkdir(parents=True, exist_ok=True)

    test_ds = load_from_disk(args.data)
    n = min(args.n_samples, len(test_ds))
    print(f"Computing IG for {n} contracts ...")

    high_delta_count = 0
    summary = []

    for i in tqdm(range(n)):
        code = test_ds[i]["source"]
        sha  = hashlib.sha256(code.encode()).hexdigest()[:12]

        result = get_ig_attributions(
            model, tokenizer, code,
            max_length=cfg["student_codet5"]["max_length"],
            device=device,
            n_steps=args.n_steps,
            baseline_mode=args.baseline,
        )
        result["contract_sha"]   = sha
        result["true_label_idx"] = test_ds[i]["label"]

        if abs(result["convergence_delta"]) > 0.05:
            high_delta_count += 1

        json_path = out_dir / f"{sha}.json"
        with open(json_path, "w") as f:
            json.dump(result, f)
        summary.append({k: result[k] for k in
                        ["contract_sha", "pred_class_idx", "confidence",
                         "convergence_delta", "baseline_mode"]})

    with open("results/ig_summary.json", "w") as f:
        json.dump({
            "n_samples":         n,
            "n_steps":           args.n_steps,
            "baseline_mode":     args.baseline,
            "high_delta_count":  high_delta_count,
            "high_delta_pct":    high_delta_count / n,
            "samples":           summary,
        }, f, indent=2)

    print(f"\nIG complete. High-delta warnings: {high_delta_count}/{n} "
          f"({high_delta_count/n:.1%})")
    if high_delta_count / n > 0.1:
        print("  > 10% high-delta — rerun with --n_steps 100 before publication.")
    print("Run explain/correlation.py to compute Spearman ρ.")


if __name__ == "__main__":
    main()
