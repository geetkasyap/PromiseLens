"""Hardened batched inference runner for PromiseBench-MX (Colab T4 / GPU hosts).

P0 hardening (Audit §§02, 08, 10):
- Disables `trust_remote_code` by default (explicit `--trust-remote-code` opt-in).
- Aligns tokenizer with `--adapter-dir` when `tokenizer.json` exists.
- Never silently truncates prompts! Measures true token lengths with `truncation=False` and marks
  rows exceeding `--max-prompt-tokens` explicitly as `prompt_overflow`.
- Defaults `--max-new-tokens 320` (never 256) and records per-row `stop_reason` (`eos`/`length`),
  `prompt_tokens`, `generated_tokens`, and optional run manifest (`--manifest-out`).
- Records exact base revision, adapter SHA-256, library versions, and decoding config.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validator import DEFAULT_MAX_NEW_TOKENS, DEFAULT_MAX_PROMPT_TOKENS  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_prompt(tokenizer, system_prompt: str, input_obj: dict[str, Any], embed_system_in_user: bool = False) -> str:
    payload = json.dumps(input_obj, ensure_ascii=False)
    if embed_system_in_user:
        messages = [{"role": "user", "content": f"{system_prompt}\n\nINPUT:\n{payload}"}]
    else:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": payload},
        ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True, help="Exact HF base model ID")
    parser.add_argument("--adapter-dir", default=None, help="Optional PEFT LoRA adapter directory")
    parser.add_argument("--revision", default=None, help="Pinned HF commit revision SHA")
    parser.add_argument("--system-prompt", type=Path, required=True)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-prompt-tokens", type=int, default=DEFAULT_MAX_PROMPT_TOKENS, help="Fail-closed cap aligned with predict.py (no silent truncation)")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS, help="Generation cap (default 320; avoid 256)")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--embed-system-in-user", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true", help="Opt-in remote code (disabled by default)")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.max_new_tokens < 320:
        print(f"WARNING: max_new_tokens={args.max_new_tokens} < 320 may truncate 2-event JSON outputs.", file=sys.stderr)

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    system_prompt = args.system_prompt.read_text(encoding="utf-8").strip()
    rows = load_jsonl(args.input_jsonl)
    if args.limit > 0:
        rows = rows[: args.limit]

    use_adapter_tok = bool(args.adapter_dir) and (Path(args.adapter_dir) / "tokenizer.json").exists()
    tok_src = args.adapter_dir if use_adapter_tok else args.model_id
    tok_rev = None if use_adapter_tok else args.revision
    tokenizer = AutoTokenizer.from_pretrained(tok_src, revision=tok_rev, trust_remote_code=args.trust_remote_code)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    load_kwargs: dict[str, Any] = {"device_map": "auto", "trust_remote_code": args.trust_remote_code}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    else:
        load_kwargs["dtype"] = dtype

    print(f"Loading base model: {args.model_id} (revision={args.revision}, 4bit={args.load_in_4bit}, trust_remote_code={args.trust_remote_code})...")
    t_load = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model_id, revision=args.revision, **load_kwargs)
    adapter_sha = None
    peft_ver = None
    if args.adapter_dir:
        import peft
        from peft import PeftModel
        peft_ver = peft.__version__
        sf = Path(args.adapter_dir) / "adapter_model.safetensors"
        if sf.exists():
            adapter_sha = sha256_file(sf)
        print(f"Loading LoRA adapter from: {args.adapter_dir} (sha256={adapter_sha})")
        model = PeftModel.from_pretrained(model, args.adapter_dir)
    model.eval()
    load_seconds = round(time.perf_counter() - t_load, 3)

    # Pre-check prompt token lengths WITHOUT silent truncation
    eligible_items: list[tuple[dict[str, Any], str, int]] = []
    overflow_items: list[tuple[dict[str, Any], int]] = []
    for r in rows:
        p = build_prompt(tokenizer, system_prompt, r["input"], args.embed_system_in_user)
        p_len = len(tokenizer(p, add_special_tokens=False)["input_ids"])
        if p_len > args.max_prompt_tokens:
            overflow_items.append((r, p_len))
        else:
            eligible_items.append((r, p, p_len))

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    n_done = 0
    eos_id = tokenizer.eos_token_id
    length_stops = 0

    results_by_id: dict[str, dict[str, Any]] = {}
    for row, p_len in overflow_items:
        results_by_id[row["id"]] = {
            "id": row["id"],
            "raw_prediction": "",
            "stop_reason": "prompt_overflow",
            "prompt_tokens": p_len,
            "generated_tokens": 0,
        }

    for start in range(0, len(eligible_items), args.batch_size):
        batch = eligible_items[start : start + args.batch_size]
        prompts = [x[1] for x in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False).to(model.device)
        in_len = int(enc["input_ids"].shape[1])
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_id,
            )
        for (row, _, p_len), seq in zip(batch, gen):
            gen_ids = seq[in_len:]
            # Strip trailing pad tokens to determine true stop reason
            non_pad = gen_ids.tolist()
            while non_pad and non_pad[-1] == tokenizer.pad_token_id and non_pad[-1] != eos_id:
                non_pad.pop()
            gen_len = len(non_pad)
            ended_eos = eos_id is not None and gen_len > 0 and (
                (isinstance(eos_id, int) and non_pad[-1] == eos_id)
                or (isinstance(eos_id, (list, tuple)) and non_pad[-1] in eos_id)
            )
            stop_reason = "eos" if ended_eos else ("length" if gen_len >= args.max_new_tokens else "other")
            if stop_reason == "length":
                length_stops += 1
            out_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            results_by_id[row["id"]] = {
                "id": row["id"],
                "raw_prediction": out_text,
                "stop_reason": stop_reason,
                "prompt_tokens": p_len,
                "generated_tokens": gen_len,
            }
        n_done += len(batch)
        elapsed = time.perf_counter() - t0
        print(f"[{n_done}/{len(eligible_items)}] elapsed={elapsed:.1f}s ({n_done/max(elapsed,1e-6):.2f} rows/s)", flush=True)

    # Preserve input order deterministically
    with args.output_jsonl.open("w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(results_by_id[row["id"]], ensure_ascii=False) + "\n")

    total = round(time.perf_counter() - t0, 3)
    print(f"DONE: {len(rows)} rows (overflow={len(overflow_items)}, length_stops={length_stops}) in {total:.1f}s -> {args.output_jsonl}")

    manifest_path = args.manifest_out or args.output_jsonl.with_suffix(".manifest.json")
    manifest = {
        "model_id": args.model_id,
        "base_revision": args.revision,
        "adapter_dir": str(args.adapter_dir) if args.adapter_dir else None,
        "adapter_sha256": adapter_sha,
        "tokenizer_source": "adapter" if use_adapter_tok else "base",
        "quantization": "nf4_4bit" if args.load_in_4bit else ("fp16" if torch.cuda.is_available() else "fp32"),
        "trust_remote_code": args.trust_remote_code,
        "embed_system_in_user": args.embed_system_in_user,
        "system_prompt_sha256": sha256_file(args.system_prompt),
        "input_jsonl": str(args.input_jsonl),
        "input_sha256": sha256_file(args.input_jsonl),
        "output_sha256": sha256_file(args.output_jsonl),
        "batch_size": args.batch_size,
        "max_prompt_tokens": args.max_prompt_tokens,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "rows_total": len(rows),
        "prompt_overflow_count": len(overflow_items),
        "length_stop_count": length_stops,
        "load_seconds": load_seconds,
        "inference_seconds": total,
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft_ver,
            "cuda": torch.version.cuda,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
