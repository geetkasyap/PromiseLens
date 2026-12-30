"""Clean Hugging Face Hub uploader for PromiseLens-4B-MX (supports LoRA adapter & optional merged weights).

Requires interactive login (`hf auth login` or HF_TOKEN env var). Never hardcode tokens!

Usage:
  python training/hf_push.py --repo-id geetkasyap/PromiseLens-4B-MX --adapter-dir release/adapter_s2
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True, help="e.g. geetkasyap/PromiseLens-4B-MX")
    parser.add_argument("--adapter-dir", type=Path, required=True, help="Remapped LoRA adapter directory (model.layers.*)")
    parser.add_argument("--merged-dir", type=Path, default=None, help="Optional merged weights directory")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True, private=args.private)
    print(f"Created/verified HF repo: https://huggingface.co/{args.repo_id}")

    upload_src = args.merged_dir if args.merged_dir else args.adapter_dir
    for p in sorted(upload_src.iterdir()):
        if p.is_file() and p.name != "README.md":
            print(f"Uploading {p.name} ({p.stat().st_size / 1e6:.2f} MB)...")
            api.upload_file(path_or_fileobj=str(p), path_in_repo=p.name, repo_id=args.repo_id, repo_type="model")

    # Upload Model Card as README.md plus docs, manifest, examples, schemas, eval, demo, LICENSE
    for rel in ["MODEL_CARD.md", "DATASET_CARD.md", "LICENSE", "RELEASE_MANIFEST.json"]:
        fp = args.root / rel
        if fp.exists():
            dest = "README.md" if rel == "MODEL_CARD.md" else rel
            api.upload_file(path_or_fileobj=str(fp), path_in_repo=dest, repo_id=args.repo_id, repo_type="model")

    for folder in ["schema", "evaluation", "inference", "demo", "benchmark", "results", "examples"]:
        d = args.root / folder
        if d.exists():
            api.upload_folder(
                folder_path=str(d),
                path_in_repo=folder,
                repo_id=args.repo_id,
                repo_type="model",
                ignore_patterns=["__pycache__/*", "*.pyc", "_*"],
            )
    print(f"DONE! Live at: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
