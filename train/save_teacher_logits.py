"""
Step 2: Save teacher soft-label logits for offline knowledge distillation.

WHY OFFLINE KD:
  Online KD on 8 GB VRAM:
    Teacher (QLoRA inference) = ~3.5 GB
    Student (CodeT5 training) = ~1 GB
    Optimizer states          = ~2 GB
    Activations + gradients   = ~3 GB
    TOTAL                     = ~9.5 GB → OOM

  Offline KD:
    Phase 1 (this script): teacher inference only → logits saved to disk
    Phase 2 (distill_student.py): student trains from logits, teacher never loaded
    VRAM in Phase 2 = ~6 GB (fits comfortably)

  Logits saved at T=1 (raw). Temperature scaling applied in distill_student.py.
  This is fully equivalent to online KD when teacher is deterministic.
  (Mirzadeh et al., 2020 — Improved KD via Teacher Assistant.)
"""

import argparse
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk
from peft import PeftModel
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_config(path: str) -> dict:
    return yaml.safe_load(open(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",       default="train/config.yaml")
    parser.add_argument("--teacher_dir",  default="models/teacher")
    parser.add_argument("--batch_size",   type=int, default=2)
    parser.add_argument("--output",       default="teacher_logits/train_logits.pt")
    args = parser.parse_args()

    cfg    = load_config(args.config)
    splits = Path(cfg["data"]["splits_dir"])

    # ── load teacher ──────────────────────────────────────────────────────────
    teacher_dir = Path(args.teacher_dir)
    assert teacher_dir.exists(), (
        f"Teacher not found at {teacher_dir}. Run finetune_teacher_qlora.py first."
    )

    # Detect whether teacher was saved as QLoRA (has adapter_config.json) or FP16
    is_qlora = (teacher_dir / "adapter_config.json").exists()
    print(f"Loading teacher from {teacher_dir} ({'QLoRA' if is_qlora else 'FP16'}) ...")

    tokenizer = AutoTokenizer.from_pretrained(str(teacher_dir), use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if is_qlora:
        # Reload base model with 4-bit, merge adapter
        from transformers import BitsAndBytesConfig
        teacher_model_id = cfg["teacher"]["model_id"]
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=cfg["teacher"]["quantization"],
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=cfg["teacher"]["double_quant"],
        )
        base = AutoModelForSequenceClassification.from_pretrained(
            teacher_model_id,
            quantization_config=bnb_config,
            device_map={"": 0},
            num_labels=cfg["num_labels"],
        )
        teacher = PeftModel.from_pretrained(base, str(teacher_dir)).eval()
    else:
        teacher = AutoModelForSequenceClassification.from_pretrained(
            str(teacher_dir),
            device_map={"": 0},
            num_labels=cfg["num_labels"],
        ).eval()

    # LLaMA/CodeLlama has no pad token by default; propagate to model config.
    teacher.config.pad_token_id = tokenizer.pad_token_id
    # KV cache is unnecessary for sequence classification and consumes GPU memory.
    teacher.config.use_cache = False

    # ── tokenize train split ──────────────────────────────────────────────────
    max_length = cfg["teacher"]["max_length"]
    train_ds = load_from_disk(str(splits / "train"))

    def tokenize(batch):
        return tokenizer(
            batch["source"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )

    train_ds = train_ds.map(tokenize, batched=True)
    train_ds.set_format("torch", columns=["input_ids", "attention_mask"])

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False)

    # ── inference ─────────────────────────────────────────────────────────────
    # Pre-clear any leftover allocations from model load.
    torch.cuda.empty_cache()

    all_logits = []
    print(f"Running teacher inference over {len(train_ds)} samples ...")
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader)):
            batch = {k: v.to(teacher.device) for k, v in batch.items()}
            out = teacher(**batch)
            all_logits.append(out.logits.cpu())
            # Explicitly free GPU tensors so the caching allocator can reuse them.
            del out
            del batch
            if i % 200 == 0 and i > 0:
                torch.cuda.empty_cache()

    logits_tensor = torch.cat(all_logits, dim=0)
    print(f"Logits shape: {logits_tensor.shape}")  # [N_train, num_labels]

    assert logits_tensor.shape[1] == cfg["num_labels"], (
        f"Logit dim {logits_tensor.shape[1]} != num_labels {cfg['num_labels']}"
    )

    # ── save ──────────────────────────────────────────────────────────────────
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(logits_tensor, out_path)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
