"""Release integrity & cryptographic manifest generator/verifier (zero external deps).

Splits tracked files into `source_files` (verified on EVERY checkout including CI without weights)
and `binary_files` (verified whenever release binaries are present / mandatory for release).
Reports CRLF-vs-LF drift explicitly if a Windows checkout altered text line endings.

Usage:
  python evaluation/verify_release.py --write RELEASE_MANIFEST.json
  python evaluation/verify_release.py --verify RELEASE_MANIFEST.json
  python evaluation/verify_release.py --verify-source RELEASE_MANIFEST.json
  python evaluation/verify_release.py --verify-bundle ./kaggle_release
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

SOURCE_REL_PATHS = [
    "LICENSE",
    "MODEL_CARD.md",
    "DATASET_CARD.md",
    "README.md",
    "schema/ontology.json",
    "schema/promiselens_v1.0.input.schema.json",
    "schema/promiselens_v1.0.output.schema.json",
    "schema/system_prompt.txt",
    "schema/system_prompt_explicit.txt",
    "examples/sample_input.json",
    "examples/expected_output.json",
    "benchmark/dev.jsonl",
    "benchmark/test.jsonl",
    "benchmark/challenge.jsonl",
    "benchmark/realworld_ood_probe.jsonl",
    "results/final_test/base_test.jsonl",
    "results/final_test/base_challenge.jsonl",
    "results/final_test/base_ood.jsonl",
    "results/final_test/s2_test.jsonl",
    "results/final_test/s2_test_report.json",
    "results/final_test/s2_challenge.jsonl",
    "results/final_test/s2_challenge_report.json",
    "results/final_test/s2_ood.jsonl",
    "results/final_test/s2_ood_report.json",
    "results/run1_dev/base_qwen35_4b_zs_dev.jsonl",
    "results/run1_dev/base_qwen35_4b_zs_dev_report.json",
    "results/run1_dev/promiselens_4b_r1_dev.jsonl",
    "results/run1_dev/promiselens_4b_r1_dev_report.json",
    "evaluation/validator.py",
    "evaluation/evaluate.py",
    "evaluation/data_audit.py",
    "evaluation/audit_replay.py",
    "evaluation/colab_eval.py",
    "data/generate_dataset.py",
    "data/train.jsonl",
    "data/train_v2_2000.jsonl",
    "data/reliability.py",
    "training/stage2_qlora_polish.py",
    "training/run_kaggle_gpu.py",
    "tests/test_reliability.py",
    "tests/test_promiselens_p0.py",
    "docs/PromiseLens_v2_3_model_handoff.md",
    "inference/grounding.py",
    "inference/scheduler.py",
    "inference/predict.py",
    "demo/replay_demo.py",
]

BINARY_REL_PATHS = [
    "release/adapter_s2/adapter_config.json",
    "release/adapter_s2/adapter_model.safetensors",
    "release/adapter_s2/chat_template.jinja",
    "release/adapter_s2/tokenizer.json",
    "release/adapter_s2/tokenizer_config.json",
    "release/adapter_s2/README.md",
]

_TEXT_EXTS = {".py", ".json", ".jsonl", ".md", ".txt", ".yml", ".yaml", ".jinja", ""}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_hashes(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    entry: dict[str, Any] = {"bytes": len(raw), "sha256": sha256_bytes(raw)}
    if path.suffix.lower() in _TEXT_EXTS and b"\x00" not in raw[:2048]:
        lf = raw.replace(b"\r\n", b"\n")
        entry["sha256_lf"] = sha256_bytes(lf)
    return entry


def inspect_safetensors_header(path: Path) -> dict[str, Any]:
    """Pure-stdlib safetensors header inspection (sizes, dtypes, layer indices, full-attn binding)."""
    with path.open("rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hlen).decode("utf-8"))
    meta = header.pop("__metadata__", {})
    dtypes = Counter(v["dtype"] for v in header.values())
    pair_mods = Counter(k.split(".")[-3] for k in header if k.endswith(".lora_A.weight"))
    all_layers = sorted({int(k.split("layers.")[1].split(".")[0]) for k in header if "layers." in k})
    attn_layers = sorted({int(k.split("layers.")[1].split(".")[0]) for k in header if ".q_proj.lora_A.weight" in k})
    total_elems = 0
    for v in header.values():
        n = 1
        for d in v["shape"]:
            n *= d
        total_elems += n
    return {
        "bytes": path.stat().st_size,
        "header_bytes": hlen,
        "metadata": meta,
        "tensor_count": len(header),
        "dtypes": dict(dtypes),
        "total_elements": total_elems,
        "lora_pairs_by_module": dict(sorted(pair_mods.items())),
        "layer_count": len(all_layers),
        "layer_indices": all_layers,
        "full_attention_qkv_layers": attn_layers,
        "architecture_note": (
            "Qwen3.5-4B hybrid 3:1 layout: 32 MLP layers (down/gate/up) and 8 full softmax "
            "attention layers ([3,7,11,15,19,23,27,31]) with q/k/v/o LoRA pairs."
        ),
    }


def build_manifest(root: Path = ROOT, *, allow_partial_source_only: bool = False) -> dict[str, Any]:
    source_files: dict[str, dict[str, Any]] = {}
    missing_source: list[str] = []
    for rel in SOURCE_REL_PATHS:
        p = root / rel
        if p.exists():
            source_files[rel] = file_hashes(p)
        else:
            missing_source.append(rel)
    if missing_source:
        raise FileNotFoundError(f"Missing required canonical source files: {missing_source}")

    binary_files: dict[str, dict[str, Any]] = {}
    missing_binary: list[str] = []
    for rel in BINARY_REL_PATHS:
        p = root / rel
        if p.exists():
            binary_files[rel] = file_hashes(p)
        else:
            missing_binary.append(rel)
    if missing_binary and not allow_partial_source_only:
        raise FileNotFoundError(
            f"Refusing to write full release manifest with missing binary files: {missing_binary}. "
            "Pass --allow-partial-source-only only for non-release source checks."
        )

    sf_path = root / "release/adapter_s2/adapter_model.safetensors"
    cfg_path = root / "release/adapter_s2/adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    return {
        "manifest_version": "2.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": "PromiseLens-4B-MX",
        "schema_version": "1.0",
        "policy_version": "2.3.0-failclosed",
        "complete_release_manifest": not missing_binary,
        "line_ending_policy": "LF enforced via .gitattributes; sha256_lf included for Windows diagnostics",
        "adapter_provenance": {
            "base_model_name_or_path": cfg.get("base_model_name_or_path"),
            "base_model_revision": cfg.get("revision"),
            "peft_type": cfg.get("peft_type"),
            "peft_version": cfg.get("peft_version"),
            "r": cfg.get("r"),
            "lora_alpha": cfg.get("lora_alpha"),
            "target_modules": cfg.get("target_modules"),
            "sha256": binary_files.get("release/adapter_s2/adapter_model.safetensors", {}).get("sha256"),
        },
        "adapter_safetensors_inspection": inspect_safetensors_header(sf_path) if sf_path.exists() else None,
        "local_verification_status": {
            "reference_weights_sha256_matches_stage2": binary_files.get(
                "release/adapter_s2/adapter_model.safetensors", {}
            ).get("sha256") == "a1b9be1623dc88ae810777553333649ceb26ec523768b1eda94cd07e6a82da98",
            "base_model_load_verified_locally": False,
            "gguf_conversion_verified": False,
            "windows_llm_latency_measured": False,
            "note": "Base weights not cached locally; PyTorch/PEFT/llama.cpp parity remains an open P2 gate.",
        },
        "source_files": source_files,
        "binary_files": binary_files,
    }


def _verify_group(entries: dict[str, dict[str, Any]], root: Path) -> list[str]:
    errors: list[str] = []
    for rel, info in entries.items():
        p = root / rel
        if not p.exists():
            errors.append(f"MISSING: {rel}")
            continue
        actual = file_hashes(p)
        if actual["sha256"] != info["sha256"]:
            if info.get("sha256_lf") and actual.get("sha256_lf") == info.get("sha256_lf"):
                errors.append(f"CRLF/LF MISMATCH (content matches LF): {rel}")
            else:
                errors.append(f"SHA256 MISMATCH: {rel} (expected {info['sha256']}, got {actual['sha256']})")
    return errors


def verify_manifest(manifest_path: Path, root: Path = ROOT, *, include_binaries: bool = True) -> list[str]:
    """Verify strictly against canonical expected file lists (prevents omission bypass)."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "source_files" not in manifest:
        return ["LEGACY MANIFEST FORMAT REJECTED: expected source_files and binary_files sections"]
    errors: list[str] = []
    # 1. Require every canonical SOURCE_REL_PATHS entry to be present in manifest
    src_entries = manifest.get("source_files", {})
    for rel in SOURCE_REL_PATHS:
        if rel not in src_entries:
            errors.append(f"MANIFEST OMITS REQUIRED SOURCE FILE: {rel}")
    errors.extend(_verify_group({k: src_entries[k] for k in SOURCE_REL_PATHS if k in src_entries}, root))

    # 2. When checking full release, require every canonical BINARY_REL_PATHS entry to be present & intact
    if include_binaries:
        bin_entries = manifest.get("binary_files", {})
        if manifest.get("complete_release_manifest") is False:
            errors.append("MANIFEST MARKED INCOMPLETE (complete_release_manifest=false)")
        for rel in BINARY_REL_PATHS:
            if rel not in bin_entries:
                errors.append(f"MANIFEST OMITS REQUIRED BINARY FILE: {rel}")
        errors.extend(_verify_group({k: bin_entries[k] for k in BINARY_REL_PATHS if k in bin_entries}, root))
    return errors


def verify_bundle_against_source(bundle_dir: Path, root: Path = ROOT) -> list[str]:
    """Compare packaged HF/Kaggle release directory against current repo source (catches stale bundles)."""
    check_rels = [
        "LICENSE",
        "inference/grounding.py",
        "inference/scheduler.py",
        "inference/predict.py",
        "evaluation/validator.py",
        "evaluation/evaluate.py",
        "schema/system_prompt.txt",
        "examples/sample_input.json",
    ]
    errors: list[str] = []
    for rel in check_rels:
        src = root / rel
        dst = bundle_dir / rel
        if not src.exists():
            continue
        if not dst.exists():
            errors.append(f"BUNDLE MISSING: {rel}")
            continue
        sh, dh = file_hashes(src), file_hashes(dst)
        if sh.get("sha256_lf", sh["sha256"]) != dh.get("sha256_lf", dh["sha256"]):
            errors.append(f"BUNDLE STALE/MISMATCH: {rel}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", type=Path, default=None)
    parser.add_argument("--allow-partial-source-only", action="store_true")
    parser.add_argument("--verify", type=Path, default=None)
    parser.add_argument("--verify-source", type=Path, default=None, help="Verify source/benchmark/results subset (no binaries needed)")
    parser.add_argument("--verify-bundle", type=Path, default=None, help="Verify a packaged release dir matches current repo source")
    args = parser.parse_args()

    if args.write:
        manifest = build_manifest(ROOT, allow_partial_source_only=args.allow_partial_source_only)
        args.write.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote manifest v2.1 ({len(manifest['source_files'])} source + {len(manifest['binary_files'])} binary files, complete={manifest['complete_release_manifest']}) -> {args.write}")
        return 0
    if args.verify_source:
        errs = verify_manifest(args.verify_source, ROOT, include_binaries=False)
        if errs:
            print("SOURCE MANIFEST VERIFICATION FAILED:")
            for e in errs:
                print("  -", e)
            return 1
        print(f"SOURCE MANIFEST VERIFIED OK ({args.verify_source})")
        return 0
    if args.verify:
        errs = verify_manifest(args.verify, ROOT, include_binaries=True)
        if errs:
            print("FULL MANIFEST VERIFICATION FAILED:")
            for e in errs:
                print("  -", e)
            return 1
        print(f"FULL MANIFEST VERIFIED OK ({args.verify})")
        return 0
    if args.verify_bundle:
        errs = verify_bundle_against_source(args.verify_bundle, ROOT)
        if errs:
            print(f"BUNDLE OUT OF SYNC WITH CURRENT SOURCE ({args.verify_bundle}):")
            for e in errs:
                print("  -", e)
            return 1
        print(f"BUNDLE MATCHES CURRENT SOURCE ({args.verify_bundle})")
        return 0
    print(json.dumps(build_manifest(ROOT)["adapter_safetensors_inspection"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
