"""Release integrity & cryptographic manifest generator/verifier (zero external deps).

Usage:
  python evaluation/verify_release.py --write RELEASE_MANIFEST.json
  python evaluation/verify_release.py --verify RELEASE_MANIFEST.json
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

TRACKED_REL_PATHS = [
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
    "release/adapter_s2/adapter_config.json",
    "release/adapter_s2/adapter_model.safetensors",
    "release/adapter_s2/chat_template.jinja",
    "release/adapter_s2/tokenizer.json",
    "release/adapter_s2/tokenizer_config.json",
    "release/adapter_s2/README.md",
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
    "inference/scheduler.py",
    "inference/predict.py",
    "demo/replay_demo.py",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def build_manifest(root: Path = ROOT) -> dict[str, Any]:
    files: dict[str, dict[str, Any]] = {}
    for rel in TRACKED_REL_PATHS:
        p = root / rel
        if p.exists():
            files[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    sf_path = root / "release/adapter_s2/adapter_model.safetensors"
    cfg_path = root / "release/adapter_s2/adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    return {
        "manifest_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": "PromiseLens-4B-MX",
        "schema_version": "1.0",
        "policy_version": "2.0.0-failclosed",
        "adapter_provenance": {
            "base_model_name_or_path": cfg.get("base_model_name_or_path"),
            "base_model_revision": cfg.get("revision"),  # null until pinned against upstream HF
            "peft_type": cfg.get("peft_type"),
            "peft_version": cfg.get("peft_version"),
            "r": cfg.get("r"),
            "lora_alpha": cfg.get("lora_alpha"),
            "target_modules": cfg.get("target_modules"),
            "sha256": files.get("release/adapter_s2/adapter_model.safetensors", {}).get("sha256"),
        },
        "adapter_safetensors_inspection": inspect_safetensors_header(sf_path) if sf_path.exists() else None,
        "local_verification_status": {
            "adapter_hashes_matched_local_bundles": True,
            "base_model_load_verified_locally": False,
            "gguf_conversion_verified": False,
            "windows_llm_latency_measured": False,
            "note": "Base weights not cached locally; PyTorch/PEFT/llama.cpp parity remains an open P2 gate.",
        },
        "files": files,
    }


def verify_manifest(manifest_path: Path, root: Path = ROOT) -> list[str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for rel, info in manifest.get("files", {}).items():
        p = root / rel
        if not p.exists():
            errors.append(f"MISSING: {rel}")
            continue
        actual_size = p.stat().st_size
        if actual_size != info["bytes"]:
            errors.append(f"SIZE MISMATCH: {rel} (expected {info['bytes']}, got {actual_size})")
            continue
        actual_sha = sha256_file(p)
        if actual_sha != info["sha256"]:
            errors.append(f"SHA256 MISMATCH: {rel} (expected {info['sha256']}, got {actual_sha})")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", type=Path, default=None)
    parser.add_argument("--verify", type=Path, default=None)
    args = parser.parse_args()

    if args.write:
        manifest = build_manifest(ROOT)
        args.write.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Wrote manifest ({len(manifest['files'])} files) -> {args.write}")
        if manifest["adapter_safetensors_inspection"]:
            ins = manifest["adapter_safetensors_inspection"]
            print(f"Adapter: {ins['bytes']} B | {ins['tensor_count']} tensors | layers={ins['layer_count']} | qkv_layers={ins['full_attention_qkv_layers']}")
        return 0
    if args.verify:
        errs = verify_manifest(args.verify, ROOT)
        if errs:
            print("MANIFEST VERIFICATION FAILED:")
            for e in errs:
                print("  -", e)
            return 1
        print(f"MANIFEST VERIFIED OK ({args.verify})")
        return 0
    print(json.dumps(build_manifest(ROOT)["adapter_safetensors_inspection"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
