"""
Clean re-split with near-duplicate removal and source provenance tagging.

Works entirely from the existing (contaminated) splits + cached raw_dir repos —
no network re-download, fully reproducible.

Fixes:
  #5  Source provenance: tag each contract with source_dataset + label_quality
      (reliable = curated/solidifi/not_so_smart; heuristic = smartbugs_wild).
  #6  Near-duplicate leakage: MinHash-LSH dedup (J>0.8 char 5-shingles) on the
      FULL corpus before splitting, so no near-dup can straddle train/test.

Pipeline:
  1. Reconstruct full corpus from train+val+test splits (12,890).
  2. Tag provenance by matching normalised source hash to raw_dir files.
  3. MinHash-LSH near-dedup; keep one representative per cluster
     (prefer reliable-source member).
  4. Stratified re-split into clean train/val/test.
  5. Verify zero near-dup leakage between train and test.
  6. Re-run SMOTE → sampler_weights.pt, class_weights.pt, smote_embeddings.pkl.

Output: data/splits_clean/{train,val,test,polygon_only}/ + weight files.
"""

import argparse
import hashlib
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import Dataset, concatenate_datasets, load_from_disk
from datasketch import MinHash, MinHashLSH
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm

RELIABLE = {"smartbugs_curated", "solidifi_benchmark",
            "not_so_smart_contracts", "sc_vulnerabilities", "swc_registry"}
# Priority order: most reliable first wins on hash collision / cluster merge
PRIORITY = ["smartbugs_curated", "solidifi_benchmark", "not_so_smart_contracts",
            "sc_vulnerabilities", "swc_registry", "smartbugs_wild"]

NUM_PERM = 128
SHINGLE_K = 5
J_THRESHOLD = 0.8


def norm(s: str) -> str:
    return "".join(s.split()).lower()[:8000]


def shingles(text: str, k: int = SHINGLE_K) -> set:
    t = norm(text)
    if len(t) < k:
        return {t}
    return {t[i:i + k] for i in range(len(t) - k + 1)}


def make_minhash(text: str) -> MinHash:
    m = MinHash(num_perm=NUM_PERM)
    for sh in shingles(text):
        m.update(sh.encode("utf8"))
    return m


# ── provenance ────────────────────────────────────────────────────────────────

def build_source_map(raw_dir: Path) -> dict:
    """normalised-source SHA-256 -> source_dataset name (priority-ordered)."""
    src_map = {}
    for src in PRIORITY:
        root = raw_dir / src
        if not root.exists():
            continue
        n = 0
        for sol in root.rglob("*.sol"):
            try:
                txt = sol.read_text(errors="replace")[:8000]
            except Exception:
                continue
            if len(txt) < 50:
                continue
            h = hashlib.sha256(norm(txt).encode()).hexdigest()
            if h not in src_map:           # priority: first wins
                src_map[h] = src
            n += 1
        print(f"  {src}: {n} files scanned")
    print(f"  Unique source hashes: {len(src_map)}")
    return src_map


def tag_provenance(records: list[dict], src_map: dict) -> None:
    for r in records:
        h = hashlib.sha256(norm(r["source"]).encode()).hexdigest()
        src = src_map.get(h, "unknown")
        r["source_dataset"] = src
        r["label_quality"] = "reliable" if src in RELIABLE else "heuristic"


# ── near-dedup ────────────────────────────────────────────────────────────────

def near_dedup(records: list[dict]) -> list[dict]:
    """MinHash-LSH near-dedup. Keep one representative per cluster; prefer a
    reliable-source member so high-quality labels survive."""
    print(f"  Building {len(records)} MinHash signatures ...")
    mh = [make_minhash(r["source"]) for r in tqdm(records, desc="  MinHash")]

    lsh = MinHashLSH(threshold=J_THRESHOLD, num_perm=NUM_PERM)
    for i, m in enumerate(mh):
        lsh.insert(str(i), m)

    # Union-find over near-dup edges
    parent = list(range(len(records)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    print("  Querying LSH for near-dup clusters ...")
    for i, m in enumerate(tqdm(mh, desc="  Cluster")):
        for j in lsh.query(m):
            j = int(j)
            if j != i:
                union(i, j)

    clusters = defaultdict(list)
    for i in range(len(records)):
        clusters[find(i)].append(i)

    prio = {s: k for k, s in enumerate(PRIORITY)}
    kept = []
    n_removed = 0
    for members in clusters.values():
        if len(members) == 1:
            kept.append(members[0])
            continue
        # prefer most reliable source, then longest source
        best = min(members, key=lambda i: (
            prio.get(records[i]["source_dataset"], 99),
            -len(records[i]["source"]),
        ))
        kept.append(best)
        n_removed += len(members) - 1

    print(f"  Clusters: {len(clusters)}  |  removed {n_removed} near-dups  "
          f"|  kept {len(kept)}")
    return [records[i] for i in kept]


# ── split / save (mirrors preprocess.py) ──────────────────────────────────────

def stratified_split(records, cfg):
    vc = cfg["vuln_classes"]
    l2i = {v: i for i, v in enumerate(vc)}
    labels = np.array([l2i[r["label_name"]] for r in records])
    val_size, test_size = cfg["data"]["val_size"], cfg["data"]["test_size"]

    sss1 = StratifiedShuffleSplit(1, test_size=test_size, random_state=cfg["seed"])
    tv, te = next(sss1.split(records, labels))
    rel_val = val_size / (1 - test_size)
    sss2 = StratifiedShuffleSplit(1, test_size=rel_val, random_state=cfg["seed"])
    trs, vas = next(sss2.split(tv, labels[tv]))
    tr, va = tv[trs], tv[vas]
    return ([records[i] for i in tr],
            [records[i] for i in va],
            [records[i] for i in te])


def save_split(records, path, vc):
    l2i = {v: i for i, v in enumerate(vc)}
    Dataset.from_dict({
        "source":         [r["source"] for r in records],
        "label":          [l2i[r["label_name"]] for r in records],
        "chain":          [r.get("chain", "Ethereum") for r in records],
        "label_name":     [r["label_name"] for r in records],
        "source_dataset": [r["source_dataset"] for r in records],
        "label_quality":  [r["label_quality"] for r in records],
    }).save_to_disk(str(path))
    print(f"  Saved {len(records)} -> {path}")


def verify_no_leakage(train, test):
    def sig_set(recs):
        return {hashlib.sha256(norm(r["source"]).encode()).hexdigest() for r in recs}
    overlap = sig_set(train) & sig_set(test)
    print(f"  Exact-hash train/test overlap: {len(overlap)}")
    # MinHash near-dup spot check: 150 test vs all train
    import random
    rng = random.Random(42)
    sample = rng.sample(test, min(150, len(test)))
    train_mh = [make_minhash(r["source"]) for r in train]
    lsh = MinHashLSH(threshold=J_THRESHOLD, num_perm=NUM_PERM)
    for i, m in enumerate(train_mh):
        lsh.insert(str(i), m)
    near = sum(1 for r in sample if lsh.query(make_minhash(r["source"])))
    print(f"  Near-dup leakage (150 test sampled, J>{J_THRESHOLD}): {near}/{len(sample)}")
    return len(overlap), near


# ── SMOTE (mirrors preprocess.run_smote_pipeline) ─────────────────────────────

def run_smote(train, cfg, out_dir, device):
    from imblearn.over_sampling import SMOTE
    from transformers import AutoTokenizer, T5EncoderModel
    vc = cfg["vuln_classes"]
    l2i = {v: i for i, v in enumerate(vc)}
    enc_id = cfg["student_codet5"]["model_id"]
    max_len = cfg["student_codet5"]["max_length"]
    texts = [r["source"] for r in train]
    labels = np.array([l2i[r["label_name"]] for r in train])

    counts = Counter(labels.tolist())
    k = min(cfg["imbalance"]["smote_k_neighbors"], min(counts.values()) - 1)
    k = max(k, 1)

    print("  Loading T5 encoder for SMOTE embeddings ...")
    tok = AutoTokenizer.from_pretrained(enc_id, use_fast=False)
    encoder = T5EncoderModel.from_pretrained(enc_id).eval().to(device)
    embs = []
    for i in tqdm(range(0, len(texts), 32), desc="  CLS emb"):
        b = tok(texts[i:i+32], return_tensors="pt", padding=True,
                truncation=True, max_length=max_len).to(device)
        with torch.no_grad():
            embs.append(encoder(**b).last_hidden_state[:, 0, :].cpu().numpy())
    embs = np.vstack(embs)

    X, y = SMOTE(random_state=cfg["seed"], k_neighbors=k).fit_resample(embs, labels)
    with open(out_dir / "smote_embeddings.pkl", "wb") as f:
        pickle.dump({"embeddings": X, "labels": y}, f)

    sc, oc = Counter(y.tolist()), Counter(labels.tolist())
    sw = torch.tensor([sc[l] / oc[l] for l in labels], dtype=torch.float32)
    torch.save(sw, out_dir / "sampler_weights.pt")
    cw = compute_class_weight("balanced", classes=np.unique(labels), y=labels)
    torch.save(torch.tensor(cw, dtype=torch.float32), out_dir / "class_weights.pt")
    print(f"  SMOTE: {len(labels)} -> {len(X)}; weights saved")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="train/config.yaml")
    ap.add_argument("--in_dir", default="data/splits")
    ap.add_argument("--out_dir", default="data/splits_clean")
    ap.add_argument("--skip_smote", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    vc = cfg["vuln_classes"]
    raw_dir = Path(cfg["data"]["raw_dir"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n[1/6] Reconstructing full corpus from existing splits ...")
    full_ds = concatenate_datasets(
        [load_from_disk(f"{args.in_dir}/{s}") for s in ["train", "val", "test"]])
    records = [dict(r) for r in full_ds]
    print(f"  Full corpus: {len(records)} contracts")

    print("\n[2/6] Tagging source provenance ...")
    src_map = build_source_map(raw_dir)
    tag_provenance(records, src_map)
    pq = Counter(r["label_quality"] for r in records)
    print(f"  Reliable: {pq['reliable']}  Heuristic: {pq['heuristic']}")

    print("\n[3/6] Near-duplicate removal (MinHash-LSH, J>0.8) ...")
    clean = near_dedup(records)

    print("\n[4/6] Stratified re-split ...")
    train, val, test = stratified_split(clean, cfg)
    print(f"  train:{len(train)}  val:{len(val)}  test:{len(test)}")
    for name, recs in [("train", train), ("test", test)]:
        c = Counter(r["label_name"] for r in recs)
        print(f"  {name}: " + "  ".join(f"{k}={c.get(k,0)}" for k in vc))

    print("\n[5/6] Saving + verifying leakage ...")
    save_split(train, out_dir / "train", vc)
    save_split(val, out_dir / "val", vc)
    save_split(test, out_dir / "test", vc)
    # polygon_only: cross-chain simulation subset of new test (mark chain Polygon)
    import random
    rng = random.Random(cfg["seed"])
    poly = [dict(r, chain="Polygon") for r in rng.sample(test, min(580, len(test)))]
    save_split(poly, out_dir / "polygon_only", vc)
    n_exact, n_near = verify_no_leakage(train, test)

    with open(out_dir / "label_map.json", "w") as f:
        json.dump({v: i for i, v in enumerate(vc)}, f, indent=2)
    with open(out_dir / "clean_split_stats.json", "w") as f:
        json.dump({
            "corpus_before": len(records),
            "corpus_after_dedup": len(clean),
            "removed_near_dups": len(records) - len(clean),
            "train": len(train), "val": len(val), "test": len(test),
            "exact_overlap": n_exact, "near_dup_leakage_sample": n_near,
            "provenance": dict(Counter(r["source_dataset"] for r in clean)),
            "label_quality": dict(Counter(r["label_quality"] for r in clean)),
            "train_dist": dict(Counter(r["label_name"] for r in train)),
            "test_dist": dict(Counter(r["label_name"] for r in test)),
        }, f, indent=2)

    if not args.skip_smote:
        print("\n[6/6] SMOTE pipeline on clean train ...")
        run_smote(train, cfg, out_dir, device)
    else:
        print("\n[6/6] SMOTE skipped")

    print(f"\nClean resplit complete -> {out_dir}\n")


if __name__ == "__main__":
    main()
