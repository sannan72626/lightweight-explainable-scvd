"""
Step 1: Fine-tune teacher (CodeLlama-7B) with QLoRA on RTX 3050 (8 GB VRAM).

If CUDA OOM occurs after 1-2 batches:
  python train/finetune_teacher_qlora.py --config train/config.yaml \\
         --model bigcode/starcoder2-3b --precision fp16

StarCoder2-3B at FP16 = ~6 GB; fits with gradient checkpointing.
Document any fallback in results/teacher_model_used.txt.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import load_from_disk
from peft import (LoraConfig, TaskType,
                  get_peft_model, prepare_model_for_kbit_training)
from transformers import EarlyStoppingCallback
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          BitsAndBytesConfig, Trainer, TrainingArguments)


# ── config ────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    cfg = yaml.safe_load(open(path))
    assert cfg["num_labels"] == len(cfg["vuln_classes"]), (
        f"num_labels={cfg['num_labels']} != len(vuln_classes)={len(cfg['vuln_classes'])}"
    )
    return cfg


# ── dataset ───────────────────────────────────────────────────────────────────

def load_splits(cfg: dict, tokenizer):
    splits_dir = Path(cfg["data"]["splits_dir"])
    max_length  = cfg["teacher"]["max_length"]

    def tokenize(batch):
        return tokenizer(
            batch["source"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )

    train_ds = load_from_disk(str(splits_dir / "train")).map(tokenize, batched=True)
    val_ds   = load_from_disk(str(splits_dir / "val")).map(tokenize, batched=True)
    train_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    val_ds.set_format("torch",   columns=["input_ids", "attention_mask", "label"])
    return train_ds, val_ds


# ── metrics ───────────────────────────────────────────────────────────────────

def make_compute_metrics(num_labels: int):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        f1 = f1_score(labels, preds, average="macro", zero_division=0)
        return {"eval_f1": f1}
    return compute_metrics


# ── model ─────────────────────────────────────────────────────────────────────

def build_qlora_model(model_id: str, cfg_t: dict, num_labels: int):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg_t["quantization"],       # nf4
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=cfg_t["double_quant"],
    )
    # device_map={"": 0}: place all layers on GPU 0 without dispatch_model,
    # which calls .to() on quantized tensors and raises a ValueError in
    # bitsandbytes >= 0.40. "auto" triggers dispatch_model; {"": 0} bypasses it.
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map={"": 0},
        num_labels=num_labels,
    )
    model = prepare_model_for_kbit_training(model)
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=cfg_t["lora_r"],
        lora_alpha=cfg_t["lora_alpha"],
        target_modules=cfg_t["target_modules"],
        lora_dropout=cfg_t["lora_dropout"],
        bias="none",
        task_type=TaskType.SEQ_CLS,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


def build_fp16_model(model_id: str, num_labels: int):
    """Fallback: StarCoder2-3B at FP16 for VRAM-constrained environments."""
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        num_labels=num_labels,
    )
    return model


# ── training ──────────────────────────────────────────────────────────────────

def train(args):
    cfg = load_config(args.config)
    cfg_t = cfg["teacher"]
    seed  = cfg["seed"]

    model_id = args.model or cfg_t["model_id"]
    use_qlora = (args.precision == "qlora")

    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"\nTeacher model: {model_id}")
    print(f"Mode: {'QLoRA NF4' if use_qlora else 'FP16 (fallback)'}\n")

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    if tokenizer.pad_token is None:
        # LLaMA / CodeLlama have no pad token — use EOS as pad.
        # Must also set padding_side="right" for seq-cls and propagate to model config.
        tokenizer.pad_token    = tokenizer.eos_token
        tokenizer.padding_side = "right"

    train_ds, val_ds = load_splits(cfg, tokenizer)

    if use_qlora:
        model = build_qlora_model(model_id, cfg_t, cfg["num_labels"])
    else:
        model = build_fp16_model(model_id, cfg["num_labels"])

    # Propagate pad token to model so LlamaForSequenceClassification can handle
    # batch_size > 1 correctly during training.
    model.config.pad_token_id = tokenizer.pad_token_id

    # Load class weights for weighted CE — but HuggingFace Trainer uses
    # compute_loss override; simpler to subclass or use label_smoothing.
    # WeightedCE is applied in distill_student.py (student training).
    # Teacher fine-tune uses standard CE; imbalance is moderate at teacher stage.
    sampler_weights_path = Path(cfg["data"]["splits_dir"]) / "sampler_weights.pt"

    training_args = TrainingArguments(
        output_dir="models/teacher",
        num_train_epochs=cfg_t["max_epochs"],
        per_device_train_batch_size=cfg_t["batch_size"],
        gradient_accumulation_steps=cfg_t["grad_accum_steps"],
        learning_rate=cfg_t["lr"],
        lr_scheduler_type="cosine",
        warmup_steps=cfg_t["warmup_steps"],
        optim=cfg_t["optimizer"],         # adamw_bnb_8bit offloads optimizer to CPU
        fp16=use_qlora,
        bf16=False,
        gradient_checkpointing=True,      # saves ~40% VRAM
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        report_to="none",
        seed=seed,
        dataloader_num_workers=0,         # avoid Windows multiprocessing issues
        per_device_eval_batch_size=2,     # 7B model on 8GB: small eval batch to avoid OOM
        eval_accumulation_steps=4,        # offload eval logits to CPU every 4 batches
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=make_compute_metrics(cfg["num_labels"]),
        callbacks=[EarlyStoppingCallback(
            early_stopping_patience=cfg_t["patience"]
        )],
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    model.save_pretrained("models/teacher")
    tokenizer.save_pretrained("models/teacher")
    print("\nTeacher saved → models/teacher/")

    # Record which model was actually used
    Path("results").mkdir(exist_ok=True)
    with open("results/teacher_model_used.txt", "w") as f:
        f.write(f"model_id: {model_id}\n")
        f.write(f"mode: {'qlora_nf4' if use_qlora else 'fp16_fallback'}\n")


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",    default="train/config.yaml")
    parser.add_argument("--model",     default=None,
                        help="Override model_id (e.g. bigcode/starcoder2-3b)")
    parser.add_argument("--precision", default="qlora",
                        choices=["qlora", "fp16"],
                        help="qlora = NF4 4-bit (default); fp16 = OOM fallback")
    parser.add_argument("--resume_from_checkpoint", default=None,
                        help="Path to checkpoint dir to resume from (e.g. models/teacher/checkpoint-1692)")
    args = parser.parse_args()
    train(args)
