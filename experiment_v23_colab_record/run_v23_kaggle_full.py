"""Turnkey reproducible Kaggle GPU pipeline for PromiseLens v2.3 Phases 4-7.

Run on Kaggle (T4 x2 / P100, ~30 GB System RAM, 30 hrs/week free) so:
  1. Winning adapter + reports persist automatically in `/kaggle/working/` output!
  2. ~30 GB System RAM handles fresh high-precision fp16/bf16 merging + llama.cpp GGUF
     conversion (Q5_K_M / Q4_K_M) without Colab free's 12.7 GB RAM OOM risk.

Usage inside a Kaggle Notebook code cell (Internet ON, GPU T4 or P100):
  !python run_v23_kaggle_full.py --out-dir /kaggle/working/pl_v23 --do-merge-gguf
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import zipfile

PINNED_BASE_SHA = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
REF_ADAPTER_SHA = "a1b9be1623dc88ae810777553333649ceb26ec523768b1eda94cd07e6a82da98"
REF_TOK_SHA = "a5cd9732badce41de57e6efce8302930ded1c1188c5f81feb2bd6c24c4a1941f"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], *, cwd: pathlib.Path | None = None, env: dict | None = None) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def setup_repo_and_adapter(wd: pathlib.Path) -> None:
    if not (wd / ".git").exists():
        run(["git", "clone", "--depth", "1", "https://github.com/geetkasyap/PromiseLens.git", str(wd)])
    ad = wd / "release/adapter_s2"
    ad.mkdir(parents=True, exist_ok=True)
    base_raw = "https://raw.githubusercontent.com/geetkasyap/PromiseLens_TotalRawData/main/huggingface"
    downloads = {
        ad / "adapter_model.safetensors": (
            "https://media.githubusercontent.com/media/geetkasyap/PromiseLens_TotalRawData/main/huggingface/adapter_model.safetensors",
            REF_ADAPTER_SHA,
        ),
        ad / "tokenizer.json": (f"{base_raw}/tokenizer.json", REF_TOK_SHA),
    }
    for fn in ("adapter_config.json", "chat_template.jinja", "tokenizer_config.json", "README.md"):
        if not (ad / fn).exists():
            downloads[ad / fn] = (f"{base_raw}/{fn}", None)
    for dest, (url, exp_sha) in downloads.items():
        if not dest.exists() or (exp_sha and sha256_file(dest) != exp_sha):
            run(["curl", "-L", "--fail", "-sS", "-o", str(dest), url])
        if exp_sha:
            got = sha256_file(dest)
            assert got == exp_sha, f"SHA mismatch on {dest.name}: {got}"
    run([sys.executable, "data/reliability.py"], cwd=wd)


def build_patched_trainer(wd: pathlib.Path, out_dir: pathlib.Path) -> pathlib.Path:
    orig = (wd / "training/stage2_qlora_polish.py").read_text("utf-8")
    patched = (
        orig.replace(
            "    if args.enable_grad_checkpointing:\n        base.gradient_checkpointing_enable()",
            "    if args.enable_grad_checkpointing:\n"
            "        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})\n"
            "        base.enable_input_require_grads()",
        )
        .replace(
            "                if step == 1 or step % 15 == 0 or step == total_steps:",
            "                if step == 1 or step % (1 if total_steps <= 60 else 15) == 0 or step == total_steps:",
        )
        .replace(
            '"script_provenance": "reconstructed_port_of_live_colab_t4_recipe",',
            '"script_provenance": "v23_patched_gc_use_reentrant_false_input_require_grads_all_steps_logged",',
        )
    )
    assert patched != orig
    p = out_dir / "stage2_qlora_gc.py"
    p.write_text(patched, encoding="utf-8")
    return p


def zip_dir(zip_path: pathlib.Path, src: pathlib.Path, prefix: str) -> None:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                zf.write(f, arcname=str(pathlib.Path(prefix) / f.relative_to(src)))


def merge_and_export_gguf(wd: pathlib.Path, adapter_dir: pathlib.Path, out_dir: pathlib.Path, sha: str) -> None:
    """Phase 7: Fresh high-precision CPU/GPU merge (NEVER 4-bit!) + llama.cpp Qwen3.5 GGUF check."""
    merged_dir = out_dir / "merged_fp16"
    print("=== PHASE 7: MERGING INTO FRESH FP16 BASE (NEVER 4-BIT) ===", flush=True)
    merge_code = f"""
import json, pathlib, torch, gc
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tok = AutoTokenizer.from_pretrained({str(adapter_dir)!r}, trust_remote_code=False)
base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-4B", revision={sha!r}, dtype=torch.float16,
    device_map="cpu", low_cpu_mem_usage=True, trust_remote_code=False
)
model = PeftModel.from_pretrained(base, {str(adapter_dir)!r})
merged = model.merge_and_unload()
out = pathlib.Path({str(merged_dir)!r})
out.mkdir(parents=True, exist_ok=True)
merged.save_pretrained(str(out), safe_serialization=True, max_shard_size="2GB")
tok.save_pretrained(str(out))
print("MERGED_FP16_SAVED:", out)
"""
    run([sys.executable, "-c", merge_code])

    # Clone/build llama.cpp and check Qwen3.5 converter support
    lcpp = out_dir / "llama.cpp"
    if not lcpp.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(lcpp)])
    run(["cmake", "-B", str(lcpp / "build"), "-S", str(lcpp), "-DLLAMA_CURL=OFF"])
    run(["cmake", "--build", str(lcpp / "build"), "--config", "Release", "-j", "4", "--target", "llama-quantize", "llama-cli", "llama-bench"])

    f16_gguf = out_dir / "PromiseLens-4B-MX-v2.3-F16.gguf"
    run([sys.executable, str(lcpp / "convert_hf_to_gguf.py"), str(merged_dir), "--outfile", str(f16_gguf), "--outtype", "f16"])
    for qtype in ("Q5_K_M", "Q4_K_M"):
        q_out = out_dir / f"PromiseLens-4B-MX-v2.3-{qtype}.gguf"
        run([str(lcpp / "build/bin/llama-quantize"), str(f16_gguf), str(q_out), qtype])
        print(f"GGUF_{qtype}: {q_out.stat().st_size/1e9:.2f} GB sha256={sha256_file(q_out)}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/kaggle/working/promiselens_v23"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/kaggle/working/pl_v23_out"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--base-sha", default=PINNED_BASE_SHA)
    ap.add_argument("--do-merge-gguf", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    setup_repo_and_adapter(args.work_dir)
    trainer = build_patched_trainer(args.work_dir, args.out_dir)

    cand_dir = args.out_dir / "candidate"
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # Train (48 steps, ~45 min on T4; immediately saved to persistent /kaggle/working/!)
    run([
        sys.executable, "-u", str(trainer),
        "--model-id", "Qwen/Qwen3.5-4B",
        "--revision", args.base_sha,
        "--adapter-in", str(args.work_dir / "release/adapter_s2"),
        "--adapter-out", str(cand_dir),
        "--train-jsonl", str(args.work_dir / "release/reliability/continuation.jsonl"),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--micro-batch", "1",
        "--grad-accum", "16",
        "--max-len", "1280",
        "--seed", "42",
        "--enable-grad-checkpointing",
    ], cwd=args.work_dir, env=env)

    # Save adapter zip IMMEDIATELY before any eval or merge!
    zip_dir(args.out_dir / "v23_ep2_adapter.zip", cand_dir, "candidate")
    ep1 = args.out_dir / "candidate_ep1"
    if ep1.exists():
        zip_dir(args.out_dir / "v23_ep1_adapter.zip", ep1, "candidate_ep1")
    print("PERSISTED ADAPTER ZIPS IMMEDIATELY IN", args.out_dir, flush=True)

    # Run strict evals on informal_dev, ood, dev, challenge, test
    for sp_name, sp_rel in [
        ("informal_dev", "release/reliability/informal_dev.jsonl"),
        ("ood", "benchmark/realworld_ood_probe.jsonl"),
        ("dev", "benchmark/dev.jsonl"),
        ("challenge", "benchmark/challenge.jsonl"),
        ("test", "benchmark/test.jsonl"),
    ]:
        out_j = args.out_dir / f"{sp_name}_ep2.jsonl"
        rep_j = args.out_dir / f"{sp_name}_ep2_report.json"
        run([
            sys.executable, str(args.work_dir / "evaluation/colab_eval.py"),
            "--model-id", "Qwen/Qwen3.5-4B", "--revision", args.base_sha,
            "--adapter-dir", str(cand_dir),
            "--system-prompt", str(args.work_dir / "schema/system_prompt.txt"),
            "--input-jsonl", str(args.work_dir / sp_rel),
            "--output-jsonl", str(out_j),
            "--batch-size", "8", "--load-in-4bit", "--max-new-tokens", "320", "--embed-system-in-user",
        ])
        run([
            sys.executable, str(args.work_dir / "evaluation/evaluate.py"),
            "--gold", str(args.work_dir / sp_rel), "--pred", str(out_j),
            "--require-eos", "--strict-audit", "--strict-timezone", "--decision-audit",
            "--out", str(rep_j),
        ])

    if args.do_merge_gguf:
        merge_and_export_gguf(args.work_dir, cand_dir, args.out_dir, args.base_sha)

    print("ALL DONE! Outputs safely persisted in:", args.out_dir, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
