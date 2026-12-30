"""One-command Kaggle dataset + model bundler for PromiseLens-4B-MX & PromiseBench-MX-v1.

Creates a clean folder with dataset-metadata.json ready for `kaggle datasets create -p ...`
or manual drag-and-drop upload on Kaggle.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", required=True, help="Your Kaggle username")
    parser.add_argument("--slug", default="promiselens-4b-mx-and-promisebench-mx")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("./kaggle_release"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()

    out = args.out_dir
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    # Copy model adapter files
    shutil.copytree(args.adapter_dir, out / "adapter")
    # Copy docs + schemas + benchmark + train + eval + results + demo + examples
    for rel in ["README.md", "MODEL_CARD.md", "DATASET_CARD.md", "LICENSE", "RELEASE_MANIFEST.json"]:
        src = args.root / rel
        if src.exists():
            shutil.copy2(src, out / rel)
    for folder in ["schema", "benchmark", "evaluation", "inference", "demo", "results", "examples"]:
        src_d = args.root / folder
        if src_d.exists():
            shutil.copytree(
                src_d,
                out / folder,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_*"),
            )
    # Include clean synthetic train splits (100% synthetic, zero PII)
    (out / "data").mkdir(exist_ok=True)
    for fn in ["generate_dataset.py", "generate_train_v2.py", "train.jsonl", "train_v2_2000.jsonl", "pilot_150.jsonl"]:
        src = args.root / "data" / fn
        if src.exists():
            shutil.copy2(src, out / "data" / fn)

    meta = {
        "title": "PromiseLens-4B-MX & PromiseBench-MX-v1",
        "id": f"{args.username}/{args.slug}",
        "licenses": [{"name": "apache-2.0"}],
    }
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Prepared Kaggle release bundle -> {out}")
    print(f"Upload via CLI: kaggle datasets create -p {out} --dir-mode zip")


if __name__ == "__main__":
    main()
