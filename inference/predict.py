"""Hardened standalone local inference CLI for PromiseLens v1.0 (base or PEFT LoRA adapter).

P0 hardening (Audit §§02, 08, 09, 10):
- Aligns tokenizer source with `--adapter` when shipped (`tokenizer.json`), avoiding mismatch.
- Disables `trust_remote_code` by default (explicit `--trust-remote-code` opt-in).
- Refuses accidental 14.9 GiB float32 CPU load unless `--allow-cpu-fp32` is explicitly passed.
- Defaults `max_new_tokens=320` (avoids truncating 2-event outputs at 256 tokens) and checks stop reason.
- Validates output via strict duplicate-key/nonfinite-rejecting parser and routes through the shared
  fail-closed policy engine (`pilot` confirmation mode by default).
- Supports pinned `--revision` and emits content-free diagnostic metadata (`--manifest-out`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "inference"))

from scheduler import DEFAULT_LEAD_MINUTES, ground_prediction, schedule_events  # noqa: E402
from validator import DEFAULT_MAX_NEW_TOKENS, DEFAULT_MAX_PROMPT_TOKENS, parse_and_validate, validate_input  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def predict_conversation(
    model,
    tokenizer,
    system_prompt: str,
    payload: dict[str, Any],
    *,
    max_new_tokens: int = 320,
    max_prompt_tokens: int = 1500,
) -> dict[str, Any]:
    messages = [{"role": "user", "content": f"{system_prompt}\n\nINPUT:\n{json.dumps(payload, ensure_ascii=False)}"}]
    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    import torch

    enc = tokenizer(prompt, return_tensors="pt", truncation=False)
    prompt_tokens = int(enc["input_ids"].shape[1])
    if prompt_tokens > max_prompt_tokens:
        return {
            "raw_output": "",
            "stop_reason": "prompt_overflow",
            "prompt_tokens": prompt_tokens,
            "generated_tokens": 0,
            "latency_ms": 0.0,
        }

    enc = {k: v.to(model.device) for k, v in enc.items()}
    eos_ids = tokenizer.eos_token_id
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=eos_ids,
            eos_token_id=eos_ids,
        )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    gen_ids = out[0][prompt_tokens:]
    gen_len = int(gen_ids.shape[0])
    ended_eos = eos_ids is not None and gen_len > 0 and (
        (isinstance(eos_ids, int) and int(gen_ids[-1]) == eos_ids)
        or (isinstance(eos_ids, (list, tuple)) and int(gen_ids[-1]) in eos_ids)
    )
    stop_reason = "eos" if ended_eos else ("length" if gen_len >= max_new_tokens else "other")
    raw_output = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return {
        "raw_output": raw_output,
        "stop_reason": stop_reason,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": gen_len,
        "latency_ms": round(latency_ms, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Hardened PromiseLens v1.0 local inference CLI")
    parser.add_argument("--model", required=True, help="HF model ID or local merged model dir")
    parser.add_argument("--revision", default=None, help="Pinned HF commit SHA / revision for base model")
    parser.add_argument("--adapter", type=Path, default=None, help="Optional PEFT LoRA adapter dir")
    parser.add_argument("--input-json", type=Path, required=True, help="Input JSON matching v1.0 input schema")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS, help="Generation cap (default 320; avoid 256)")
    parser.add_argument("--max-prompt-tokens", type=int, default=DEFAULT_MAX_PROMPT_TOKENS, help="Fail-closed prompt token cap (shared constant)")
    parser.add_argument("--reference-time", default=None, help="Historical replay ISO-8601 clock ONLY; defaults to current UTC live time")
    parser.add_argument("--local-context-json", type=Path, default=None, help="Optional trusted local envelope JSON (revisions, account_id, verified evidence)")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load base in 4-bit NF4 (CUDA/bitsandbytes)")
    parser.add_argument("--allow-cpu-fp32", action="store_true", help="Explicitly permit ~15 GiB float32 CPU load")
    parser.add_argument("--trust-remote-code", action="store_true", help="Opt-in remote code (disabled by default)")
    parser.add_argument("--policy-mode", choices=["pilot", "hardened"], default="pilot")
    parser.add_argument("--lead-minutes", type=int, default=DEFAULT_LEAD_MINUTES)
    parser.add_argument("--manifest-out", type=Path, default=None, help="Optional content-free run metadata JSON")
    args = parser.parse_args()

    if args.max_new_tokens < 320:
        print(f"WARNING: max_new_tokens={args.max_new_tokens} < 320 may truncate multi-event JSON outputs.", file=sys.stderr)

    # Validate input payload strictly BEFORE loading model weights!
    payload = json.loads(args.input_json.read_text(encoding="utf-8"))
    inp_errs = validate_input(payload, strict_timezone=True)
    if inp_errs:
        print(json.dumps({"error": "invalid_input", "validation_errors": inp_errs}, indent=2), file=sys.stderr)
        return 2
    local_ctx = json.loads(args.local_context_json.read_text(encoding="utf-8")) if args.local_context_json else None

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    has_cuda = torch.cuda.is_available()
    if not has_cuda and not args.load_in_4bit and not args.allow_cpu_fp32:
        print(
            "ERROR: No CUDA GPU detected. Refusing silent float32 CPU load (~14.9 GiB for 4B weights). "
            "Use a quantized GGUF/llama.cpp worker, a CUDA GPU, --load-in-4bit, or pass --allow-cpu-fp32.",
            file=sys.stderr,
        )
        return 2

    sys_prompt = (ROOT / "schema" / "system_prompt.txt").read_text(encoding="utf-8").strip()

    # Always align tokenizer with adapter bundle when present
    use_adapter_tok = args.adapter is not None and (args.adapter / "tokenizer.json").exists()
    tok_src = str(args.adapter) if use_adapter_tok else args.model
    tok_rev = None if use_adapter_tok else args.revision
    tok = AutoTokenizer.from_pretrained(tok_src, revision=tok_rev, trust_remote_code=args.trust_remote_code)

    load_kwargs: dict[str, Any] = {
        "device_map": "auto" if has_cuda else "cpu",
        "trust_remote_code": args.trust_remote_code,
    }
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        load_kwargs["dtype"] = torch.float16 if has_cuda else torch.float32

    t_load = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, **load_kwargs)
    adapter_sha256 = None
    if args.adapter is not None:
        from peft import PeftModel
        sf = args.adapter / "adapter_model.safetensors"
        if sf.exists():
            adapter_sha256 = _sha256_file(sf)
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    load_ms = round((time.perf_counter() - t_load) * 1000.0, 2)

    result = predict_conversation(
        model,
        tok,
        sys_prompt,
        payload,
        max_new_tokens=args.max_new_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
    )

    if result["stop_reason"] == "eos":
        parsed, errs = parse_and_validate(result["raw_output"], payload, strict_timezone=True)
    else:
        parsed, errs = None, [f"incomplete_generation:{result['stop_reason']}"]

    if args.reference_time:
        ref_dt = datetime.fromisoformat(args.reference_time.replace("Z", "+00:00"))
        if ref_dt.tzinfo is None:
            print("ERROR: --reference-time must include explicit UTC offset (Z or ±HH:MM).", file=sys.stderr)
            return 2
        ref_clock = ref_dt.astimezone(timezone.utc)
    else:
        ref_clock = datetime.now(timezone.utc)

    decisions = (
        schedule_events(
            parsed,
            payload["current_user_id"],
            payload.get("scheduling_policy"),
            lead_minutes=args.lead_minutes,
            input_obj=payload,
            reference_time=ref_clock,
            policy_mode=args.policy_mode,
            local_context=local_ctx,
        )
        if parsed is not None and not errs
        else [
            {
                "action": "HOLD_FOR_REVIEW",
                "review_required": True,
                "reason": errs[0] if errs else "generation_failed",
                "blocks_state_mutation": True,
                "preserves_existing_alarm": True,
                "closes_commitment": False,
                "trigger_at": None,
                "trigger_utc": None,
            }
        ]
    )

    print(
        json.dumps(
            {
                "stop_reason": result["stop_reason"],
                "validation_errors": errs,
                "parsed_output": parsed,
                "grounded_output": ground_prediction(parsed, payload) if parsed is not None else None,
                "policy_decisions": decisions,
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    if args.manifest_out:
        # Content-free manifest (never stores message text, prompts, or personal identifiers)
        manifest = {
            "model_id": args.model,
            "base_revision": args.revision,
            "adapter_sha256": adapter_sha256,
            "tokenizer_source": "adapter" if use_adapter_tok else "base",
            "quantization": "nf4_4bit" if args.load_in_4bit else ("fp16" if has_cuda else "fp32"),
            "trust_remote_code": args.trust_remote_code,
            "policy_mode": args.policy_mode,
            "lead_minutes": args.lead_minutes,
            "max_new_tokens": args.max_new_tokens,
            "load_ms": load_ms,
            "prompt_tokens": result["prompt_tokens"],
            "generated_tokens": result["generated_tokens"],
            "inference_latency_ms": result["latency_ms"],
            "stop_reason": result["stop_reason"],
            "validation_ok": not errs,
            "validation_error_count": len(errs),
        }
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main())
