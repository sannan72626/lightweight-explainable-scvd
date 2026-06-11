"""
Step 3: Distill student model from offline teacher logits.

FIX #4: Uses WeightedRandomSampler (from sampler_weights.pt) to mirror
SMOTE oversampling ratios in the tokenizer-based training loop, without
needing source code for synthetic embeddings.

KD LOSS:
  L_total = α * L_CE(student, hard_labels) + (1-α) * L_KD(student, teacher_soft)
  L_CE: cross-entropy with per-class weights (class_weights.pt)
  L_KD: KL divergence at temperature T; T² scaling restores gradient magnitude
  α=0.5, T=4 (ablated in eval/ablation.py —type kd_temperature)
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from datasets import load_from_disk
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_cosine_schedule_with_warmup)


# ── config ────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    cfg = yaml.safe_load(open(path))
    assert cfg["num_labels"] == len(cfg["vuln_classes"])
    return cfg


# ── KD loss ───────────────────────────────────────────────────────────────────

def focal_ce_loss(logits, labels, class_weights, gamma: float = 2.0):
    """Focal loss CE term: down-weights easy examples, focuses on hard ones.
    Lin et al. (2017). gamma=0 reduces to standard cross-entropy."""
    ce = F.cross_entropy(logits, labels, weight=class_weights, reduction="none")
    pt = torch.exp(-ce)
    return ((1 - pt) ** gamma * ce).mean()


def distillation_loss(student_logits, teacher_logits, labels,
                      class_weights, T: float = 4.0, alpha: float = 0.5,
                      focal_gamma: float = 0.0):
    if focal_gamma > 0:
        ce_loss = focal_ce_loss(student_logits, labels, class_weights, focal_gamma)
    else:
        ce_loss = F.cross_entropy(student_logits, labels, weight=class_weights)

    if alpha >= 1.0:
        return ce_loss  # supervised baseline — no KD term

    soft_teacher = F.softmax(teacher_logits / T, dim=-1)
    soft_student = F.log_softmax(student_logits / T, dim=-1)
    # batchmean reduction + T² scaling (Hinton et al., 2015)
    kd_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (T ** 2)

    return alpha * ce_loss + (1 - alpha) * kd_loss


# ── dataset ───────────────────────────────────────────────────────────────────

class DistillDataset(torch.utils.data.Dataset):
    def __init__(self, hf_dataset, teacher_logits: torch.Tensor, tokenizer,
                 max_length: int):
        assert len(hf_dataset) == len(teacher_logits), (
            f"Dataset size {len(hf_dataset)} != logits size {len(teacher_logits)}. "
            "Re-run save_teacher_logits.py."
        )
        self.ds             = hf_dataset
        self.teacher_logits = teacher_logits
        self.tokenizer      = tokenizer
        self.max_length     = max_length

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.ds[idx]["source"],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels":         torch.tensor(self.ds[idx]["label"], dtype=torch.long),
            "teacher_logits": self.teacher_logits[idx],
        }


# ── train loop ────────────────────────────────────────────────────────────────

def train_student(model, loader, val_loader, optimizer, scheduler,
                  class_weights, cfg_kd, device, max_epochs, patience, out_dir):
    T     = cfg_kd["temperature"]
    alpha = cfg_kd["alpha"]
    best_f1    = -1.0
    no_improve = 0
    history    = []

    for epoch in range(max_epochs):
        model.train()
        total_loss = 0.0
        t0 = time.time()

        for batch in tqdm(loader, desc=f"Epoch {epoch+1}/{max_epochs}", leave=False):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)
            t_logits       = batch["teacher_logits"].to(device)

            out = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = distillation_loss(
                out.logits, t_logits, labels,
                class_weights.to(device), T=T, alpha=alpha,
                focal_gamma=cfg_kd.get("focal_gamma", 0.0),
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        # Validation
        val_f1 = evaluate(model, val_loader, device)
        elapsed = time.time() - t0
        avg_loss = total_loss / len(loader)
        print(f"  Epoch {epoch+1}: loss={avg_loss:.4f}  val_f1={val_f1:.4f}  "
              f"time={elapsed:.0f}s")
        history.append({"epoch": epoch + 1, "loss": avg_loss, "val_f1": val_f1})

        if val_f1 > best_f1:
            best_f1 = val_f1
            no_improve = 0
            model.save_pretrained(out_dir)
            print(f"    Best model saved (val_f1={best_f1:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch+1} (patience={patience})")
                break

    return history, best_f1


def evaluate(model, loader, device) -> float:
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            preds = out.logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(batch["labels"].numpy())
    return f1_score(all_labels, all_preds, average="macro", zero_division=0)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",       default="train/config.yaml")
    parser.add_argument("--student",      required=True,
                        choices=["codet5", "distilbert", "codebert"])
    parser.add_argument("--logits",       default="teacher_logits/train_logits.pt")
    parser.add_argument("--temp",         type=float, default=None,
                        help="Override KD temperature")
    parser.add_argument("--alpha",        type=float, default=None,
                        help="Override KD alpha (1.0 = supervised CE-only, no KD)")
    parser.add_argument("--seed",         type=int,   default=None,
                        help="Override random seed (for 3-seed training runs)")
    parser.add_argument("--focal_gamma",  type=float, default=None,
                        help="Focal loss gamma (0=off, 2.0=standard focal)")
    parser.add_argument("--out_dir",      default=None,
                        help="Override output directory")
    args = parser.parse_args()

    cfg = load_config(args.config)
    # Use codebert config key if student is codebert, else look up normally
    student_key = f"student_{args.student}"
    if student_key not in cfg:
        raise ValueError(f"No config section '{student_key}' in config.yaml")
    cfg_s = cfg[student_key]
    cfg_kd = dict(cfg["kd"])
    if args.temp is not None:
        cfg_kd["temperature"] = args.temp
    if args.alpha is not None:
        cfg_kd["alpha"] = args.alpha
    if args.focal_gamma is not None:
        cfg_kd["focal_gamma"] = args.focal_gamma
    splits_dir = Path(cfg["data"]["splits_dir"])

    seed = args.seed if args.seed is not None else cfg["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nStudent: {args.student}  Seed: {seed}  Device: {device}")

    # Load splits
    train_hf = load_from_disk(str(splits_dir / "train"))
    val_hf   = load_from_disk(str(splits_dir / "val"))

    # Load teacher logits
    logits_path = Path(args.logits)
    assert logits_path.exists(), (
        f"Teacher logits not found at {logits_path}. "
        "Run save_teacher_logits.py first."
    )
    teacher_logits = torch.load(logits_path)
    assert len(teacher_logits) == len(train_hf), (
        f"Logits length {len(teacher_logits)} != train size {len(train_hf)}"
    )

    # Load class weights
    cw_path = splits_dir / "class_weights.pt"
    assert cw_path.exists(), "class_weights.pt missing. Run preprocess.py first."
    class_weights = torch.load(cw_path)

    # FIX #4: WeightedRandomSampler from SMOTE-derived weights
    sw_path = splits_dir / "sampler_weights.pt"
    if sw_path.exists():
        sample_weights = torch.load(sw_path)
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        shuffle = False
        print("  Using WeightedRandomSampler (SMOTE-derived weights)")
    else:
        sampler = None
        shuffle = True
        print("  WARNING: sampler_weights.pt not found. Using random shuffle.")

    # Tokenizer + datasets
    tokenizer = AutoTokenizer.from_pretrained(cfg_s["model_id"], use_fast=False)
    train_ds  = DistillDataset(train_hf, teacher_logits, tokenizer, cfg_s["max_length"])
    val_ds    = DistillDataset(val_hf,
                               torch.zeros(len(val_hf), cfg["num_labels"]),
                               tokenizer, cfg_s["max_length"])

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg_s["batch_size"],
        sampler=sampler,
        shuffle=shuffle if sampler is None else False,
        num_workers=0,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg_s["batch_size"],
                            shuffle=False, num_workers=0)

    # Model — dropout kwarg differs by architecture
    dropout = cfg_s.get("dropout", 0.1)
    model_id_lower = cfg_s["model_id"].lower()
    if "t5" in model_id_lower:
        dropout_kwargs = {"dropout_rate": dropout}
    elif "distilbert" in model_id_lower:
        dropout_kwargs = {"dropout": dropout, "seq_classif_dropout": dropout}
    else:
        dropout_kwargs = {"hidden_dropout_prob": dropout,
                          "attention_probs_dropout_prob": dropout}
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg_s["model_id"],
        num_labels=cfg["num_labels"],
        **dropout_kwargs,
    ).to(device)

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg_s["lr"],
        weight_decay=cfg_s["weight_decay"],
    )
    total_steps   = len(train_loader) * cfg_s["max_epochs"]
    scheduler     = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=cfg_s["warmup_steps"],
        num_training_steps=total_steps,
    )

    if args.out_dir:
        out_dir = args.out_dir
    else:
        tag = args.student
        if args.temp is not None:
            tag += f"_T{int(args.temp)}"
        if args.focal_gamma is not None and args.focal_gamma > 0:
            tag += f"_focal{args.focal_gamma:.0f}"
        if args.seed is not None:
            tag += f"_s{args.seed}"
        if args.alpha is not None and args.alpha >= 1.0:
            tag += "_supervised"
        out_dir = f"models/student/{tag}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    history, best_f1 = train_student(
        model, train_loader, val_loader, optimizer, scheduler,
        class_weights, cfg_kd, device,
        max_epochs=cfg_s["max_epochs"],
        patience=cfg_s["patience"],
        out_dir=out_dir,
    )

    # Save training history
    Path("results").mkdir(exist_ok=True)
    with open(f"results/{args.student}_training_history.json", "w") as f:
        json.dump({"history": history, "best_val_f1": best_f1}, f, indent=2)

    tokenizer.save_pretrained(out_dir)

    print(f"\nDone. Best val F1 = {best_f1:.4f}")
    print(f"Model saved → {out_dir}/")


if __name__ == "__main__":
    main()
