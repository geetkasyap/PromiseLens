"""Stage-2 targeted LoRA refinement starting directly from Adaption AutoScientist Run 1 checkpoint.

PROVENANCE NOTE (Audit §11):
The original Stage-2 Colab T4 run (`loss: 0.02491 -> 0.00045`, `7533.9s`, peak `11,926 MB` VRAM)
was patched live inside Google Colab (`Untitled0.ipynb`) and was not exported back to this repo
at the time of release. This script is a faithful reconstructed port of the live Colab recipe:
- Completion-only `logits_to_keep` slicing (avoids 248,320-vocab full-sequence fp32 logit OOM on 15 GB T4)
- 5-bucket fixed padding `[768, 896, 1024, 1152, 1280]` (stops `Qwen3_5GatedDeltaNet` Triton autotune storms)
- `micro_batch=1, grad_accum=16` (`eff_batch=16`), explicit `dtype=torch.float16`, grad checkpointing OFF by default
- Epoch-1 + final checkpointing, pinned `--revision`, `trust_remote_code` opt-in, and `run_manifest.json` logging.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

BUCKETS = (768, 896, 1024, 1152, 1280)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _bucket_for_len(seq_len: int, buckets: tuple[int, ...] = BUCKETS) -> int:
    for b in buckets:
        if seq_len <= b:
            return b
    return seq_len


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--revision", default=None, help="Pinned HF commit SHA for base model")
    parser.add_argument("--adapter-in", type=Path, required=True, help="Remapped AutoScientist Run 1 LoRA dir")
    parser.add_argument("--train-jsonl", type=Path, required=True, help="adaption_train_v2_2000.jsonl")
    parser.add_argument("--adapter-out", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable-grad-checkpointing", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true", help="Opt-in remote code (disabled by default)")
    args = parser.parse_args()

    import torch
    if not torch.cuda.is_available():
        parser.error("This QLoRA recipe requires a CUDA GPU. No weights were loaded.")
    import torch.nn.functional as F
    import transformers
    import peft
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tok_src = str(args.adapter_in) if (args.adapter_in / "tokenizer.json").exists() else args.model_id
    tok_rev = None if tok_src == str(args.adapter_in) else args.revision
    tokenizer = AutoTokenizer.from_pretrained(tok_src, revision=tok_rev, trust_remote_code=args.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Tokenize & bucket samples (completion-only boundaries recorded explicitly)
    samples: list[dict[str, Any]] = []
    skipped = 0
    for line in args.train_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        msgs = [{"role": "user", "content": row["prompt"]}]
        try:
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        c_ids = tokenizer(row["completion"].strip() + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
        total_len = len(p_ids) + len(c_ids)
        if total_len > args.max_len:
            skipped += 1
            continue
        samples.append({"p_ids": p_ids, "c_ids": c_ids, "bucket": _bucket_for_len(total_len)})
    print(f"Loaded {len(samples)} examples (skipped {skipped} > {args.max_len} tokens)", flush=True)
    if skipped or not samples:
        raise ValueError("Training requires a nonempty dataset with every example within --max-len")
    if args.adapter_in.resolve() == args.adapter_out.resolve():
        raise ValueError("The candidate must use a different adapter directory")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    print(f"Loading base {args.model_id} (revision={args.revision}, 4-bit NF4, fp16) + LoRA {args.adapter_in}...")
    base = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        revision=args.revision,
        quantization_config=bnb,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=args.trust_remote_code,
    )
    base.config.use_cache = False
    if args.enable_grad_checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, str(args.adapter_in), is_trainable=True)
    # Keep trainable LoRA weights in fp32 for stable AdamW updates
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(math.ceil(len(samples) / args.micro_batch) / args.grad_accum)
    total_steps = max(1, int(math.ceil(steps_per_epoch * args.epochs)))
    warmup = max(2, int(0.08 * total_steps))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup, num_training_steps=total_steps)

    print(
        f"Training {total_steps} optimizer steps ({args.epochs} epochs, micro_batch={args.micro_batch}, "
        f"grad_accum={args.grad_accum}, eff_batch={args.micro_batch*args.grad_accum}, lr={args.lr}, buckets={BUCKETS})...",
        flush=True,
    )
    model.train()
    t0 = time.time()
    step = 0
    accum_loss = 0.0
    loss_history: list[dict[str, Any]] = []
    optimizer.zero_grad()
    rng = random.Random(args.seed)
    pad_id = tokenizer.pad_token_id
    full_epochs = int(math.ceil(args.epochs))
    ep1_dir = args.adapter_out.parent / f"{args.adapter_out.name}_ep1"

    for ep in range(full_epochs):
        order = list(range(len(samples)))
        rng.shuffle(order)
        for bi in range(0, len(order), args.micro_batch):
            chunk = [samples[idx] for idx in order[bi : bi + args.micro_batch]]
            # Right-pad to bucket boundary to stabilize Triton GatedDeltaNet chunk count NC
            b_len = max(x["bucket"] for x in chunk)
            input_ids = torch.full((len(chunk), b_len), pad_id, dtype=torch.long)
            attn = torch.zeros((len(chunk), b_len), dtype=torch.long)
            max_comp = max(len(x["c_ids"]) for x in chunk)
            max_end = max(len(x["p_ids"]) + len(x["c_ids"]) for x in chunk)
            # Slice logits strictly to the active completion window via logits_to_keep (when micro_batch == 1)
            for row_i, x in enumerate(chunk):
                seq = x["p_ids"] + x["c_ids"]
                input_ids[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                attn[row_i, : len(seq)] = 1

            input_ids = input_ids.to(model.device)
            attn = attn.to(model.device)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                if len(chunk) == 1:
                    p_len = len(chunk[0]["p_ids"])
                    c_len = len(chunk[0]["c_ids"])
                    # Keep logits for positions [p_len - 1 .. p_len + c_len - 2] predicting c_ids
                    logits_keep = b_len - (p_len - 1)
                    out = model(input_ids=input_ids, attention_mask=attn, logits_to_keep=logits_keep)
                    comp_logits = out.logits[0, :c_len, :].float()
                    targets = torch.tensor(chunk[0]["c_ids"], dtype=torch.long, device=model.device)
                    loss = F.cross_entropy(comp_logits, targets) / args.grad_accum
                else:
                    labels = torch.full((len(chunk), b_len), -100, dtype=torch.long, device=model.device)
                    for row_i, x in enumerate(chunk):
                        p_len, c_len = len(x["p_ids"]), len(x["c_ids"])
                        labels[row_i, p_len : p_len + c_len] = torch.tensor(x["c_ids"], dtype=torch.long, device=model.device)
                    out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
                    loss = out.loss / args.grad_accum

            loss.backward()
            accum_loss += float(loss.item())
            is_last_micro = (bi + args.micro_batch) >= len(order)
            micro_idx = bi // args.micro_batch
            if (micro_idx + 1) % args.grad_accum == 0 or is_last_micro:
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                if step == 1 or step % (1 if total_steps <= 60 else 15) == 0 or step == total_steps:
                    elapsed = time.time() - t0
                    cur_lr = scheduler.get_last_lr()[0]
                    peak_mb = int(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0
                    rec = {"step": step, "epoch": ep + 1, "loss": round(accum_loss, 5), "gnorm": round(gnorm, 3), "lr": cur_lr, "elapsed_s": round(elapsed, 1), "peak_mb": peak_mb}
                    loss_history.append(rec)
                    print(f"[step {step}/{total_steps}] ep={ep+1} loss={accum_loss:.5f} gnorm={gnorm:.3f} lr={cur_lr:.2e} elapsed={elapsed:.1f}s peak={peak_mb}MB", flush=True)
                accum_loss = 0.0
                if step >= total_steps:
                    break
        if ep == 0 and full_epochs > 1:
            ep1_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ep1_dir))
            tokenizer.save_pretrained(str(ep1_dir))
            print(f"Saved epoch-1 checkpoint -> {ep1_dir}", flush=True)
        if step >= total_steps:
            break

    args.adapter_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.adapter_out))
    tokenizer.save_pretrained(str(args.adapter_out))

    manifest = {
        "script_provenance": "v23_patched_gc_use_reentrant_false_input_require_grads_all_steps_logged",
        "model_id": args.model_id,
        "base_revision": args.revision,
        "adapter_in": str(args.adapter_in),
        "adapter_in_sha256": _sha256_file(args.adapter_in / "adapter_model.safetensors"),
        "adapter_out_sha256": _sha256_file(args.adapter_out / "adapter_model.safetensors"),
        "train_jsonl": str(args.train_jsonl),
        "train_sha256": _sha256_file(args.train_jsonl),
        "examples_loaded": len(samples),
        "examples_skipped": skipped,
        "buckets": list(BUCKETS),
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "epochs": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
        "runtime_seconds": round(time.time() - t0, 1),
        "peak_vram_mb": int(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0,
        "loss_history": loss_history,
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "cuda": torch.version.cuda,
        },
    }
    (args.adapter_out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"SAVED Stage-2 polished adapter + run_manifest.json -> {args.adapter_out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
