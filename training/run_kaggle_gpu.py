"""Use --adapter-in for paired Stage 2 continuation experiments, or --tgz for the legacy pipeline:
1. Unpack & remap Adaption AutoScientist Run 1 LoRA archive (`tar.zst` + `model.language_model.layers.*` -> `model.layers.*`)
2. Run Stage-2 targeted QLoRA polish (2,000 zero-leakage rows, completion-only loss masking)
3. Evaluate Run 1 vs Stage-2 on dev.jsonl (360 rows)
4. Evaluate WINNER + unmodified Qwen/Qwen3.5-4B baseline ONCE on frozen test.jsonl (720) & challenge.jsonl (160)
5. Compute paired bootstrap 95% CIs + failure analysis + bundle all outputs for download!
"""
from __future__ import annotations

import argparse
import re
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path


def run(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def _safe_extract_tar(tf: tarfile.TarFile, dest: Path) -> None:
    dest_resolved = dest.resolve()
    for member in tf.getmembers():
        target = (dest_resolved / member.name).resolve()
        if not str(target).startswith(str(dest_resolved)):
            raise ValueError(f"Unsafe tar entry blocked: {member.name}")
    tf.extractall(dest_resolved)


def extract_and_remap(tgz_path: Path, raw_dir: Path, fixed_dir: Path) -> None:
    if not tgz_path.exists():
        raise FileNotFoundError(
            f"Stage-1 archive not found: {tgz_path}. Download or supply the Adaption AutoScientist .tgz before running."
        )
    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(tgz_path, "r:*") as tf:
            _safe_extract_tar(tf, raw_dir)
    except tarfile.ReadError:
        import zstandard as zstd
        with tgz_path.open("rb") as fh:
            data = zstd.ZstdDecompressor().stream_reader(fh).read()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tf:
            _safe_extract_tar(tf, raw_dir)

    cfg_path = next(raw_dir.rglob("adapter_config.json"))
    src = cfg_path.parent
    from safetensors.torch import load_file, save_file
    tensors = load_file(str(src / "adapter_model.safetensors"))
    fixed_dir.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.name != "adapter_model.safetensors":
            shutil.copy2(p, fixed_dir / p.name)
    remapped = {k.replace("model.language_model.layers.", "model.layers."): v for k, v in tensors.items()}
    save_file(remapped, str(fixed_dir / "adapter_model.safetensors"))
    cfg = json.loads((fixed_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("base_model_name_or_path") == "togethercomputer/Qwen3.5-4B":
        cfg["base_model_name_or_path"] = "Qwen/Qwen3.5-4B"
        (fixed_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Remapped {len(remapped)} LoRA tensors -> {fixed_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=Path("/kaggle/working/pl"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tgz", type=Path, help="Original Stage 1 archive")
    source.add_argument("--adapter-in", type=Path, help="Run a separate reliability experiment starting from the existing Stage 2 adapter")
    parser.add_argument("--output-dir", type=Path, help="Writable experiment directory for --adapter-in")
    parser.add_argument("--dataset-version", default="v1_1", help="Explicit version tag (v1_1 default; pass v1 only for historical replay)")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override explicit versioned training dir")
    parser.add_argument("--bench-dir", type=Path, default=None, help="Override explicit versioned benchmark dir")
    parser.add_argument("--base-revision", default=None, help="Pinned HF commit SHA for base model (required for release runs)")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--skip-stage2", action="store_true")
    args = parser.parse_args()

    wd = args.work_dir
    if not args.base_revision:
        from huggingface_hub import model_info
        args.base_revision = model_info("Qwen/Qwen3.5-4B").sha
        print("Pinned base revision for this run:", args.base_revision, flush=True)
    if not args.base_revision or not re.fullmatch("[0-9a-f]{40}", args.base_revision):
        parser.error("Provide a pinned 40-character HF commit SHA with --base-revision")
    revision = ["--revision", args.base_revision]
    gates = ["--require-eos", "--strict-audit", "--strict-timezone", "--decision-audit"]
    model = ["--model-id", "Qwen/Qwen3.5-4B", *revision]
    if args.adapter_in:
        if args.skip_stage2:
            parser.error("--skip-stage2 is incompatible with --adapter-in")
        res = args.output_dir or wd / "release/reliability_run"
        candidate = res / "candidate"
        if candidate.exists() or candidate.resolve() == args.adapter_in.resolve():
            raise FileExistsError(f"Choose a fresh output directory for {candidate}")
        for filename in ("adapter_config.json", "adapter_model.safetensors", "tokenizer.json"):
            if not (args.adapter_in / filename).is_file():
                raise FileNotFoundError(args.adapter_in / filename)
        run([sys.executable, str(wd / "data/reliability.py"), "--out-dir", str(res)])
        run([sys.executable, str(wd / "training/stage2_qlora_polish.py"), *model,
             "--adapter-in", str(args.adapter_in), "--adapter-out", str(candidate),
             "--train-jsonl", str(res / "continuation.jsonl"), "--epochs", str(args.epochs),
             "--lr", "1e-5", "--grad-accum", "16", "--max-len", "1280"])
        for gold in (res / "informal_dev.jsonl", wd / "benchmark/dev.jsonl", wd / "benchmark/realworld_ood_probe.jsonl"):
            for label, adapter in (("reference", args.adapter_in), ("candidate", candidate)):
                run([sys.executable, str(wd / "evaluation/colab_eval.py"), *model,
                     "--adapter-dir", str(adapter), "--system-prompt", str(wd / "schema/system_prompt.txt"),
                     "--input-jsonl", str(gold), "--output-jsonl", str(res / f"{gold.stem}_{label}.jsonl"),
                     "--batch-size", "4", "--load-in-4bit", "--max-new-tokens", "320", "--embed-system-in-user"])
            run([sys.executable, str(wd / "evaluation/evaluate.py"), *gates, "--gold", str(gold),
                 "--pred", str(res / f"{gold.stem}_candidate.jsonl"),
                 "--compare-baseline", str(res / f"{gold.stem}_reference.jsonl"),
                 "--out", str(res / f"{gold.stem}_report.json")])
        print(f"Candidate and paired development reports in {res}. No release promoted.")
        return

    res = wd / "results" / args.dataset_version
    res.mkdir(parents=True, exist_ok=True)

    r1_dir = wd / "adapter_r1_fixed"
    extract_and_remap(args.tgz, wd / "adapter_r1_raw", r1_dir)

    data_dir = args.data_dir or (wd / "data" if args.dataset_version == "v1" else wd / "data" / args.dataset_version)
    bench_dir = args.bench_dir or (wd / "benchmark" if args.dataset_version == "v1" else wd / "benchmark" / args.dataset_version)
    sys_p = str(wd / "schema" / "system_prompt.txt")
    dev_p = str(bench_dir / "dev.jsonl")
    test_p = str(bench_dir / "test.jsonl")
    chal_p = str(bench_dir / "challenge.jsonl")

    winner_dir = str(r1_dir)
    winner_name = "r1"

    if not args.skip_stage2:
        s2_dir = wd / f"adapter_s2_{args.dataset_version}"
        train_v2_path = data_dir / "adaption_train_v2_2000.jsonl"
        if not train_v2_path.exists():
            raise FileNotFoundError(
                f"Versioned training file missing: {train_v2_path}. "
                "Generate explicitly with `python data/generate_train_v2.py --out-dir ... --bench-dir ...`."
            )
        cmd = [
            sys.executable, str(wd / "training" / "stage2_qlora_polish.py"),
            *model,
            "--adapter-in", str(r1_dir),
            "--train-jsonl", str(train_v2_path),
            "--adapter-out", str(s2_dir),
            "--epochs", str(args.epochs),
            "--lr", "3e-5", "--micro-batch", "1", "--grad-accum", "16", "--max-len", "1280",
        ]
        run(cmd)
        import hashlib
        run_manifest = {
            "dataset_version": args.dataset_version,
            "train_file": str(train_v2_path),
            "train_sha256": hashlib.sha256(train_v2_path.read_bytes()).hexdigest(),
            "base_model_id": "Qwen/Qwen3.5-4B",
            "base_revision": args.base_revision,
            "adapter_out": str(s2_dir),
            "adapter_sha256": hashlib.sha256((s2_dir / "adapter_model.safetensors").read_bytes()).hexdigest() if (s2_dir / "adapter_model.safetensors").exists() else None,
        }
        (res / "pipeline_run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
        run([
            sys.executable, str(wd / "evaluation" / "colab_eval.py"),
            *model, "--adapter-dir", str(s2_dir),
            "--system-prompt", sys_p, "--input-jsonl", dev_p,
            "--output-jsonl", str(res / "promiselens_4b_s2_dev.jsonl"),
            "--batch-size", "8", "--load-in-4bit", "--max-new-tokens", "320", "--embed-system-in-user",
        ])
        run([
            sys.executable, str(wd / "evaluation" / "evaluate.py"), *gates,
            "--gold", dev_p, "--pred", str(res / "promiselens_4b_s2_dev.jsonl"),
            "--out", str(res / "promiselens_4b_s2_dev_report.json"),
        ])
        run([
            sys.executable, str(wd / "evaluation" / "failure_analysis.py"),
            "--gold", dev_p, "--pred", str(res / "promiselens_4b_s2_dev.jsonl"),
            "--out", str(res / "promiselens_4b_s2_dev_failures.json"),
        ])
        s2_rep = json.loads((res / "promiselens_4b_s2_dev_report.json").read_text(encoding="utf-8"))
        print("STAGE-2 DEV OVERALL:", json.dumps(s2_rep["overall"], indent=2), flush=True)
        # Pick winner strictly on dev primary_macro_f1 (Run 1 raw strict was 0.7728)
        if s2_rep["overall"]["primary_macro_f1"] >= 0.7728:
            winner_dir = str(s2_dir)
            winner_name = "s2"
        print(f"SELECTED FINAL FROZEN CHECKPOINT ON DEV: {winner_name} ({winner_dir})", flush=True)

    # ONE-TIME FROZEN TEST + CHALLENGE EVAL (winner + unmodified base for paired bootstrap CI!)
    for sp_name, sp_path in [("test", test_p), ("challenge", chal_p)]:
        run([
            sys.executable, str(wd / "evaluation" / "colab_eval.py"),
            *model, "--adapter-dir", winner_dir,
            "--system-prompt", sys_p, "--input-jsonl", sp_path,
            "--output-jsonl", str(res / f"promiselens_4b_{winner_name}_{sp_name}.jsonl"),
            "--batch-size", "8", "--load-in-4bit", "--max-new-tokens", "320", "--embed-system-in-user",
        ])
        run([
            sys.executable, str(wd / "evaluation" / "colab_eval.py"),
            *model,
            "--system-prompt", sys_p, "--input-jsonl", sp_path,
            "--output-jsonl", str(res / f"base_qwen35_4b_zs_{sp_name}.jsonl"),
            "--batch-size", "8", "--load-in-4bit", "--max-new-tokens", "320", "--embed-system-in-user",
        ])
        run([
            sys.executable, str(wd / "evaluation" / "evaluate.py"), *gates,
            "--gold", sp_path,
            "--pred", str(res / f"promiselens_4b_{winner_name}_{sp_name}.jsonl"),
            "--compare-baseline", str(res / f"base_qwen35_4b_zs_{sp_name}.jsonl"),
            "--out", str(res / f"promiselens_4b_{winner_name}_{sp_name}_report.json"),
        ])

    shutil.make_archive(f"/kaggle/working/promiselens_{winner_name}_final_results", "zip", str(res))
    shutil.make_archive(f"/kaggle/working/promiselens_{winner_name}_adapter", "zip", winner_dir)
    print("ALL DONE! Exported results & winning adapter zip in /kaggle/working/", flush=True)


if __name__ == "__main__":
    main()
