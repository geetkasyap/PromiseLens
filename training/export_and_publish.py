"""Unpack an AutoScientist LoRA .tgz checkpoint, verify files, merge into base weights, and run local smoke test.

Usage:
  python training/export_and_publish.py --archive best-checkpoint.tgz --base-model Qwen/Qwen3.5-4B --out-dir ./release_model --merge
"""
from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path


def _safe_extract_tar(tf: tarfile.TarFile, dest: Path) -> None:
    dest_resolved = dest.resolve()
    for member in tf.getmembers():
        target = (dest_resolved / member.name).resolve()
        if not str(target).startswith(str(dest_resolved)):
            raise ValueError(f"Unsafe tar entry blocked: {member.name}")
    tf.extractall(dest_resolved)


def inspect_and_extract(archive_path: Path, extract_dir: Path) -> Path:
    extract_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(archive_path, "r:*") as tf:
            _safe_extract_tar(tf, extract_dir)
    except tarfile.ReadError:
        # Adaption AutoScientist exports .tgz archives compressed with Zstandard (tar.zst)
        import io
        import zstandard as zstd
        print(f"Detected Zstandard-compressed tar archive: {archive_path.name}")
        with archive_path.open("rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                data = reader.read()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tf:
            _safe_extract_tar(tf, extract_dir)
    # Locate adapter_config.json (either root or nested directory)
    matches = list(extract_dir.rglob("adapter_config.json"))
    if not matches:
        raise FileNotFoundError(f"No adapter_config.json found inside {archive_path}")
    adapter_dir = matches[0].parent
    print(f"Extracted LoRA adapter to: {adapter_dir}")
    for p in sorted(adapter_dir.iterdir()):
        print(f"  - {p.name} ({p.stat().st_size / 1e6:.2f} MB)")
    return adapter_dir


def remap_qwen35_peft_keys(adapter_dir: Path, fixed_dir: Path) -> Path:
    """Remap Adaption's togethercomputer/Qwen3.5-4B LoRA keys (`model.language_model.layers.*`)
    to standard Hugging Face AutoModelForCausalLM keys (`model.layers.*`)."""
    import shutil
    from safetensors.torch import load_file, save_file

    sf_path = adapter_dir / "adapter_model.safetensors"
    tensors = load_file(str(sf_path))
    needs_remap = any("model.language_model.layers." in k for k in tensors.keys())
    if not needs_remap:
        print("LoRA keys already match AutoModelForCausalLM (no remap needed).")
        return adapter_dir

    fixed_dir.mkdir(parents=True, exist_ok=True)
    for p in adapter_dir.iterdir():
        if p.name != "adapter_model.safetensors":
            shutil.copy2(p, fixed_dir / p.name)
    remapped = {k.replace("model.language_model.layers.", "model.layers."): v for k, v in tensors.items()}
    save_file(remapped, str(fixed_dir / "adapter_model.safetensors"))
    # Normalize base_model_name_or_path for clean HF loading
    cfg_path = fixed_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("base_model_name_or_path") == "togethercomputer/Qwen3.5-4B":
        cfg["base_model_name_or_path"] = "Qwen/Qwen3.5-4B"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Remapped {len(remapped)} LoRA tensors -> {fixed_dir}")
    return fixed_dir


def merge_lora(
    base_model_id: str,
    adapter_dir: Path,
    merged_dir: Path,
    *,
    revision: str | None = None,
    trust_remote_code: bool = False,
) -> None:
    """Merge LoRA into a high-precision base checkpoint (NEVER merge into a 4-bit quantized base)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading high-precision base model {base_model_id} (revision={revision}) on CPU/GPU for merge...")
    base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        revision=revision,
        dtype=torch.float16,
        device_map="auto" if torch.cuda.is_available() else "cpu",
        trust_remote_code=trust_remote_code,
    )
    use_adapter_tok = (adapter_dir / "tokenizer.json").exists()
    tok = AutoTokenizer.from_pretrained(
        str(adapter_dir) if use_adapter_tok else base_model_id,
        revision=None if use_adapter_tok else revision,
        trust_remote_code=trust_remote_code,
    )
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    print(f"Saved merged model weights + tokenizer to: {merged_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--extract-dir", type=Path, default=Path("./adapter_extracted"))
    parser.add_argument("--merged-dir", type=Path, default=Path("./merged_model"))
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()

    adapter_dir = inspect_and_extract(args.archive, args.extract_dir)
    adapter_dir = remap_qwen35_peft_keys(adapter_dir, args.extract_dir.parent / (args.extract_dir.name + "_fixed"))
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    print("Adapter config summary:", {k: cfg.get(k) for k in ("base_model_name_or_path", "r", "lora_alpha", "lora_dropout", "target_modules")})
    if args.merge:
        merge_lora(args.base_model, adapter_dir, args.merged_dir)


if __name__ == "__main__":
    main()
