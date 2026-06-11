"""
Download released model weights from HuggingFace Hub.
Used for reproduction without re-training.

HuggingFace repo: nsl-lab/paper3-sc-vuln
  codet5-small-finetuned/
  distilbert-finetuned/
  codellama-7b-qlora-adapters/
"""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "nsl-lab/paper3-sc-vuln"

MODELS = {
    "codet5":    ("codet5-small-finetuned",      "models/student/codet5"),
    "distilbert": ("distilbert-finetuned",        "models/student/distilbert"),
    "teacher":   ("codellama-7b-qlora-adapters",  "models/teacher"),
}


def download(model_key: str, revision: str = "main"):
    if model_key not in MODELS:
        raise ValueError(f"Unknown model: {model_key}. Choose from {list(MODELS)}")

    subfolder, local_dir = MODELS[model_key]
    Path(local_dir).mkdir(parents=True, exist_ok=True)

    print(f"Downloading {model_key} from {REPO_ID}/{subfolder} → {local_dir} ...")
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="model",
        revision=revision,
        allow_patterns=f"{subfolder}/*",
        local_dir=local_dir,
        local_dir_use_symlinks=False,
    )
    print(f"  Done → {local_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", nargs="+",
                        choices=list(MODELS) + ["all"],
                        default=["all"])
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()

    keys = list(MODELS) if "all" in args.model else args.model
    for k in keys:
        download(k, args.revision)

    print("\nAll downloads complete.")


if __name__ == "__main__":
    main()
