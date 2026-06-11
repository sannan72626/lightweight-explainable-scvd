"""
Generate teacher logits from the pretrained (not fine-tuned) student model.

PURPOSE — pipeline smoke-test only:
  This script is used when the actual fine-tuned CodeLlama-7B teacher is not
  available (e.g. first run, no GPU time budgeted for teacher training).
  It produces logits from the pretrained CodeT5-small/DistilBERT weights,
  which are not task-specific. The student still learns primarily from hard
  labels (alpha=0.5 CE term), so training converges correctly.

  For real paper results: replace these logits with outputs from
  save_teacher_logits.py after running finetune_teacher_qlora.py.

  Results from mock logits will be ~5-10% F1 below teacher-distilled results.
  Label them "supervised baseline (no teacher)" in ablation tables.
"""

import argparse
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     default="train/config.yaml")
    parser.add_argument("--model_id",   default="distilbert-base-uncased",
                        help="Base model to generate mock logits from")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output",     default="teacher_logits/train_logits.pt")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    assert cfg["num_labels"] == len(cfg["vuln_classes"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nGenerating mock teacher logits from: {args.model_id}")
    print(f"Device: {device}")
    print("NOTE: These are untrained logits. Replace with save_teacher_logits.py")
    print("      output after finetune_teacher_qlora.py completes.\n")

    splits_dir = Path(cfg["data"]["splits_dir"])
    train_hf   = load_from_disk(str(splits_dir / "train"))

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_id,
        num_labels=cfg["num_labels"],
    ).to(device).eval()

    max_length = cfg["student_codet5"]["max_length"]

    def collate(batch):
        texts = [item["source"] for item in batch]
        enc   = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        return enc

    loader     = DataLoader(train_hf, batch_size=args.batch_size,
                            collate_fn=collate, shuffle=False, num_workers=0)
    all_logits = []

    print(f"Processing {len(train_hf)} training samples ...")
    with torch.no_grad():
        for batch in tqdm(loader):
            batch  = {k: v.to(device) for k, v in batch.items()}
            out    = model(**batch)
            all_logits.append(out.logits.cpu())

    logits_tensor = torch.cat(all_logits, dim=0)
    print(f"Logits shape: {logits_tensor.shape}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(logits_tensor, out_path)
    print(f"Saved mock teacher logits → {out_path}")


if __name__ == "__main__":
    main()
