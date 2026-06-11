"""
Preprocessing pipeline for multi-chain smart contract vulnerability detection.

Dataset sources (tried in order, stops when target_size reached):
  1. Paper 1 Zenodo (disabled until DOI is live)
  2. mwritescode/slither-audited-smart-contracts (HuggingFace, ~50k contracts)
  3. smartbugs-curated (GitHub, 143 labeled)
  4. SolidiFI-benchmark (GitHub, 1700 labeled)
  5. not-so-smart-contracts (crytic/Trail of Bits)
  6. SWC-registry test cases
  7. Messi-Q Smart-Contract-Dataset
  8. smartbugs-wild (large unlabeled corpus — Slither-labeled on load)

SMOTE:
  Stage A — SMOTE on T5EncoderModel CLS embeddings → smote_embeddings.pkl
            Used by embedding-only baselines only.
  Stage B — WeightedRandomSampler weights → sampler_weights.pt
            Used by tokenizer-based training (CodeT5, DistilBERT).
"""

import argparse
import json
import pickle
import random
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import Dataset, load_dataset
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm

# ── Slither detector → vulnerability class mapping ────────────────────────────
# Maps Slither detector IDs to our 6-class label scheme.
SLITHER_TO_LABEL = {
    # Reentrancy
    "reentrancy-eth":            "Reentrancy",
    "reentrancy-no-eth":         "Reentrancy",
    "reentrancy-benign":         "Reentrancy",
    "reentrancy-events":         "Reentrancy",
    "reentrancy-unlimited-gas":  "Reentrancy",
    # Integer overflow / arithmetic
    "integer-overflow":          "IntegerOverflow",
    "tautology":                 "IntegerOverflow",
    "divide-by-zero":            "IntegerOverflow",
    "incorrect-equality":        "IntegerOverflow",
    # Access control
    "access-control":            "AccessControl",
    "missing-zero-check":        "AccessControl",
    "protected-variables":       "AccessControl",
    "unprotected-upgrade":       "AccessControl",
    "suicidal":                  "AccessControl",
    "arbitrary-send-eth":        "AccessControl",
    "arbitrary-send-erc20":      "AccessControl",
    "controlled-delegatecall":   "AccessControl",
    "tx-origin":                 "AccessControl",
    # Timestamp dependence
    "timestamp":                 "TimestampDependence",
    "weak-prng":                 "TimestampDependence",
    # Unchecked calls
    "unchecked-transfer":        "UncheckedCall",
    "unchecked-lowlevel":        "UncheckedCall",
    "unchecked-send":            "UncheckedCall",
    "low-level-calls":           "UncheckedCall",
    "return-value":              "UncheckedCall",
}

PRIORITY_ORDER = [
    "Reentrancy", "IntegerOverflow", "AccessControl",
    "TimestampDependence", "UncheckedCall",
]

VULN_KEYWORDS = {
    "Reentrancy":          ["reentrancy", "reentrant", "re-entrancy"],
    "IntegerOverflow":     ["overflow", "underflow", "safemath"],
    "AccessControl":       ["ownable", "onlyowner", "access control", "tx.origin"],
    "TimestampDependence": ["block.timestamp", "now,", " now "],
    "UncheckedCall":       [".send(", ".call(", ".call{", "unchecked"],
}


# ── config ────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    cfg = yaml.safe_load(open(path))
    n, classes = cfg["num_labels"], cfg["vuln_classes"]
    assert n == len(classes), f"num_labels={n} != len(vuln_classes)={len(classes)}"
    return cfg


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ── label inference helpers ────────────────────────────────────────────────────

def label_from_slither_json(slither_json) -> str:
    """Parse Slither JSON result (list of detector dicts) → our label."""
    if not slither_json:
        return "Clean"
    try:
        if isinstance(slither_json, str):
            detectors = json.loads(slither_json)
        else:
            detectors = slither_json

        if isinstance(detectors, dict):
            detectors = detectors.get("results", {}).get("detectors", [])

        # Collect all mapped labels, sorted by priority
        found = set()
        for d in detectors:
            check = d.get("check", "") if isinstance(d, dict) else str(d)
            if check in SLITHER_TO_LABEL:
                found.add(SLITHER_TO_LABEL[check])

        for p in PRIORITY_ORDER:
            if p in found:
                return p
        return "Clean" if not found else next(iter(found))
    except Exception:
        return "Clean"


def label_from_path_and_source(path: Path, source: str) -> str:
    """Heuristic label from directory name + source keywords."""
    path_lower = str(path).lower()
    src_lower  = source.lower()
    for vuln, keywords in VULN_KEYWORDS.items():
        if any(k in path_lower for k in keywords):
            return vuln
    for vuln, keywords in VULN_KEYWORDS.items():
        if any(k in src_lower for k in keywords):
            return vuln
    return "Clean"


def infer_chain(path: Path) -> str:
    p = str(path).lower()
    if "polygon" in p or "matic" in p:
        return "Polygon"
    if "bsc" in p or "binance" in p:
        return "BinanceSmartChain"
    return "Ethereum"


# ── HuggingFace loader ────────────────────────────────────────────────────────

def load_huggingface_slither(hf_repo: str, hf_split: str,
                             target_size: int, already_have: int) -> list[dict]:
    """
    Load mwritescode/slither-audited-smart-contracts from HuggingFace.
    Each row has: address, source_code, slither (JSON string of detector results).
    """
    need = target_size - already_have
    if need <= 0:
        return []

    print(f"  Loading {hf_repo} (need up to {need} more contracts) ...")
    try:
        ds = load_dataset(hf_repo, split=hf_split, streaming=True,
                          trust_remote_code=True)
    except Exception as e:
        print(f"  HuggingFace load failed: {e}")
        return []

    records = []
    for row in tqdm(ds, desc="  HuggingFace", total=need):
        source = row.get("source_code", "") or ""
        if len(source) < 50:   # skip trivial/empty contracts
            continue

        slither_raw = row.get("slither", None)
        label = label_from_slither_json(slither_raw)

        records.append({
            "source":  source[:8000],
            "label":   label,
            "chain":   "Ethereum",   # dataset is Ethereum mainnet
            "filepath": row.get("address", "unknown"),
        })

        if len(records) >= need:
            break

    print(f"  Loaded {len(records)} contracts from HuggingFace")
    return records


# ── GitHub repo loader ────────────────────────────────────────────────────────

def clone_or_skip(url: str, dest: Path) -> bool:
    if dest.exists() and any(dest.iterdir()):
        print(f"    Already cloned: {dest.name}")
        return True
    try:
        subprocess.run(["git", "clone", "--depth", "1", url, str(dest)],
                       check=True, capture_output=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"    Clone failed: {e.stderr.decode()[:150]}")
        return False


def collect_sol_files(root: Path, limit: int = 0) -> list[dict]:
    records = []
    for sol in root.rglob("*.sol"):
        try:
            source = sol.read_text(errors="replace")
        except Exception:
            continue
        if len(source) < 50:
            continue
        records.append({
            "source":   source[:8000],
            "label":    label_from_path_and_source(sol, source),
            "chain":    infer_chain(sol),
            "filepath": str(sol),
        })
        if limit and len(records) >= limit:
            break
    return records


# ── main acquisition ──────────────────────────────────────────────────────────

def acquire_dataset(cfg: dict, raw_dir: Path) -> list[dict]:
    all_records: list[dict] = []
    target = cfg["data"].get("target_size", 25000)

    for src in cfg["data"]["dataset_sources"]:
        if not src.get("enabled", True):
            print(f"  Skip {src['name']} (disabled)")
            continue

        current = len(all_records)
        if current >= target:
            print(f"  Target {target} reached — stopping acquisition")
            break

        need = target - current
        print(f"\n  [{src['name']}] have {current}/{target}, need {need} more ...")

        src_type = src.get("type", "github")

        if src_type == "huggingface":
            recs = load_huggingface_slither(
                src["hf_repo"], src.get("hf_split", "train"),
                target, current
            )
            all_records.extend(recs)

        elif src.get("url", "").endswith(".zip"):
            import requests
            dest = raw_dir / src["name"]
            dest.mkdir(exist_ok=True)
            try:
                r = requests.get(src["url"], timeout=120, stream=True)
                r.raise_for_status()
                zp = dest / "dataset.zip"
                with open(zp, "wb") as f:
                    for chunk in r.iter_content(8192):
                        f.write(chunk)
                with zipfile.ZipFile(zp) as z:
                    z.extractall(dest)
                zp.unlink()
                recs = collect_sol_files(dest, limit=need)
                print(f"    Found {len(recs)} .sol files")
                all_records.extend(recs)
            except Exception as e:
                print(f"    Download failed: {e}")

        else:
            dest = raw_dir / src["name"]
            if clone_or_skip(src["url"], dest):
                recs = collect_sol_files(dest, limit=need)
                print(f"    Found {len(recs)} .sol files")
                all_records.extend(recs)

    # Deduplicate by source hash
    seen, unique = set(), []
    for r in all_records:
        h = hash(r["source"][:200])
        if h not in seen:
            seen.add(h)
            unique.append(r)

    print(f"\n  Total unique contracts: {len(unique)} "
          f"(removed {len(all_records)-len(unique)} duplicates)")
    return unique


# ── split & save ──────────────────────────────────────────────────────────────

def stratified_split(records: list[dict], cfg: dict):
    vuln_classes  = cfg["vuln_classes"]
    label_to_idx  = {v: i for i, v in enumerate(vuln_classes)}

    polygon   = [r for r in records if r["chain"] == "Polygon"]
    rest      = [r for r in records if r["chain"] != "Polygon"]

    labels    = np.array([label_to_idx[r["label"]] for r in rest])
    val_size  = cfg["data"]["val_size"]
    test_size = cfg["data"]["test_size"]

    sss1 = StratifiedShuffleSplit(1, test_size=test_size, random_state=cfg["seed"])
    tv_idx, te_idx = next(sss1.split(rest, labels))

    rel_val = val_size / (1 - test_size)
    sss2 = StratifiedShuffleSplit(1, test_size=rel_val, random_state=cfg["seed"])
    tv_labels = labels[tv_idx]
    tr_sub, va_sub = next(sss2.split(tv_idx, tv_labels))
    tr_idx = tv_idx[tr_sub]
    va_idx = tv_idx[va_sub]

    train = [rest[i] for i in tr_idx]
    val   = [rest[i] for i in va_idx]
    test  = [rest[i] for i in te_idx]

    print(f"\n  Split — train:{len(train)}  val:{len(val)}  "
          f"test:{len(test)}  polygon_only:{len(polygon)}")
    _dist(train, vuln_classes, "train")
    return train, val, test, polygon


def _dist(records, classes, name):
    counts = Counter(r["label"] for r in records)
    print(f"  {name} class distribution:")
    for c in classes:
        print(f"    {c}: {counts.get(c, 0)}")


def save_split(records: list[dict], path: Path, vuln_classes: list[str]):
    label_to_idx = {v: i for i, v in enumerate(vuln_classes)}
    ds = Dataset.from_dict({
        "source":     [r["source"]                for r in records],
        "label":      [label_to_idx[r["label"]]   for r in records],
        "chain":      [r["chain"]                  for r in records],
        "label_name": [r["label"]                  for r in records],
    })
    ds.save_to_disk(str(path))
    print(f"  Saved {len(ds)} → {path}")


# ── SMOTE pipeline ────────────────────────────────────────────────────────────

def run_smote_pipeline(train_records: list[dict], cfg: dict,
                       splits_dir: Path, device):
    from imblearn.over_sampling import SMOTE
    from transformers import AutoTokenizer, T5EncoderModel

    vuln_classes = cfg["vuln_classes"]
    label_to_idx = {v: i for i, v in enumerate(vuln_classes)}
    encoder_id   = cfg["student_codet5"]["model_id"]
    k_neighbors  = cfg["imbalance"]["smote_k_neighbors"]
    max_length   = cfg["student_codet5"]["max_length"]

    texts  = [r["source"] for r in train_records]
    labels = np.array([label_to_idx[r["label"]] for r in train_records])

    # Check minimum samples per class for SMOTE
    class_counts = Counter(labels.tolist())
    min_count    = min(class_counts.values())
    k_neighbors  = min(k_neighbors, min_count - 1)
    if k_neighbors < 1:
        print(f"  WARNING: min class count={min_count}, SMOTE k_neighbors set to 1")
        k_neighbors = 1

    print("  Loading T5EncoderModel for SMOTE embeddings ...")
    tokenizer = AutoTokenizer.from_pretrained(encoder_id, use_fast=False)
    encoder   = T5EncoderModel.from_pretrained(encoder_id).eval().to(device)

    embeddings = _extract_cls(texts, tokenizer, encoder, device, max_length)
    print(f"  Embeddings: {embeddings.shape}")

    # Stage A
    print("  Running SMOTE ...")
    smote = SMOTE(random_state=cfg["seed"], k_neighbors=k_neighbors)
    X_res, y_res = smote.fit_resample(embeddings, labels)
    print(f"  SMOTE: {len(labels)} → {len(X_res)} samples")

    with open(splits_dir / "smote_embeddings.pkl", "wb") as f:
        pickle.dump({"embeddings": X_res, "labels": y_res}, f)

    # Stage B — WeightedRandomSampler weights
    smote_counts = Counter(y_res.tolist())
    orig_counts  = Counter(labels.tolist())
    sample_weights = torch.tensor(
        [smote_counts[l] / orig_counts[l] for l in labels], dtype=torch.float32
    )
    torch.save(sample_weights, splits_dir / "sampler_weights.pt")

    # CE class weights
    cw = compute_class_weight("balanced", classes=np.unique(labels), y=labels)
    torch.save(torch.tensor(cw, dtype=torch.float32), splits_dir / "class_weights.pt")

    print(f"  sampler_weights.pt + class_weights.pt saved → {splits_dir}")


def _extract_cls(texts, tokenizer, encoder, device,
                 max_length=512, batch_size=32) -> np.ndarray:
    all_emb = []
    for i in tqdm(range(0, len(texts), batch_size), desc="  CLS embeddings"):
        batch = tokenizer(texts[i:i+batch_size], return_tensors="pt",
                          padding=True, truncation=True,
                          max_length=max_length).to(device)
        with torch.no_grad():
            out = encoder(**batch)
        all_emb.append(out.last_hidden_state[:, 0, :].cpu().numpy())
    return np.vstack(all_emb)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     default="train/config.yaml")
    parser.add_argument("--skip_smote", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    raw_dir    = Path(cfg["data"]["raw_dir"])
    splits_dir = Path(cfg["data"]["splits_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    # 1. Acquire
    print("\n[1/4] Acquiring dataset ...")
    records = acquire_dataset(cfg, raw_dir)

    valid = set(cfg["vuln_classes"])
    bad   = [r for r in records if r["label"] not in valid]
    if bad:
        raise ValueError(f"Unknown labels: {set(r['label'] for r in bad)}")
    print(f"  All {len(records)} labels valid")

    # 2. Split
    print("\n[2/4] Splitting ...")
    train, val, test, polygon = stratified_split(records, cfg)

    # 3. Save
    print("\n[3/4] Saving splits ...")
    vc = cfg["vuln_classes"]
    save_split(train,   splits_dir / "train",        vc)
    save_split(val,     splits_dir / "val",          vc)
    save_split(test,    splits_dir / "test",         vc)
    if polygon:
        save_split(polygon, splits_dir / "polygon_only", vc)
    else:
        print("  WARNING: No Polygon contracts — polygon_only split empty")

    with open(splits_dir / "label_map.json", "w") as f:
        json.dump({v: i for i, v in enumerate(vc)}, f, indent=2)

    # Save dataset stats for paper
    stats = {
        "total": len(records),
        "train": len(train), "val": len(val), "test": len(test),
        "polygon_only": len(polygon),
        "class_distribution": {
            "train": dict(Counter(r["label"] for r in train)),
            "test":  dict(Counter(r["label"] for r in test)),
        },
        "chain_distribution": dict(Counter(r["chain"] for r in records)),
    }
    with open(splits_dir / "dataset_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Dataset stats → {splits_dir / 'dataset_stats.json'}")

    # 4. SMOTE
    if not args.skip_smote:
        print("\n[4/4] SMOTE pipeline ...")
        run_smote_pipeline(train, cfg, splits_dir, device)
    else:
        print("\n[4/4] SMOTE skipped")

    print(f"\nPreprocessing complete. {len(records)} contracts ready.\n")


if __name__ == "__main__":
    main()
