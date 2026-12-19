"""Stage-2 targeted LoRA refinement starting directly from Adaption AutoScientist Run 1 checkpoint.

Trains strictly on verified `data/train_v2_2000.jsonl` (0 dupes, 0 dev/test/challenge leakage)
with completion-only loss masking (`labels = -100` on prompt tokens) to fix Run 1 dev errors:
- missing final closing `}` (`invalid_json: 21`)
- `due.timezone` / invalid `due.window` enum (`schema_validation_error: 31`)
- false reminders on negatives (`ar-en` sarcasm, `kn-en`, `es-en` questions, `hi-en` suggestions)
- weak ops (`UPDATE`, `CONFIRM_COMPLETE`, `PROPOSE_UPDATE`) & weak languages (`te-en`, `ml-en`, `kn-en`, `ar-en`, `multi`)
- counterfactual pairs (`FIRM` vs `CONDITIONAL` vs `TENTATIVE`) & temporal edge cases.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from peft import PeftModel
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup


class SFTCompletionOnlyDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, max_len: int = 1280) -> None:
        self.samples: list[dict[str, torch.Tensor]] = []
        raw_lines = [l for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        skipped = 0
        for line in raw_lines:
            row = json.loads(line)
            user_content = row["prompt"]
            target_text = row["completion"].strip() + tokenizer.eos_token
            msgs = [{"role": "user", "content": user_content}]
            try:
                prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

            p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            c_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]
            if len(p_ids) + len(c_ids) > max_len:
                skipped += 1
                continue
            input_ids = p_ids + c_ids
            labels = [-100] * len(p_ids) + c_ids
            self.samples.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
            })
        print(f"Loaded {len(self.samples)} examples (skipped {skipped} > {max_len} tokens)")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.samples[idx]


def make_collate(pad_id: int):
    def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_l = max(x["input_ids"].size(0) for x in batch)
        input_ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), max_l), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), max_l), dtype=torch.long)
        for i, x in enumerate(batch):
            L = x["input_ids"].size(0)
            input_ids[i, :L] = x["input_ids"]
            labels[i, :L] = x["labels"]
            attn[i, :L] = x["attention_mask"]
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}
    return collate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--adapter-in", type=Path, required=True, help="Remapped AutoScientist Run 1 LoRA dir")
    parser.add_argument("--train-jsonl", type=Path, required=True, help="adaption_train_v2_2000.jsonl")
    parser.add_argument("--adapter-out", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=1280)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(str(args.adapter_in) if (args.adapter_in / "tokenizer.json").exists() else args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ds = SFTCompletionOnlyDataset(args.train_jsonl, tokenizer, max_len=args.max_len)
    dl = DataLoader(ds, batch_size=args.micro_batch, shuffle=True, collate_fn=make_collate(tokenizer.pad_token_id))

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    print(f"Loading base {args.model_id} (4-bit NF4) + trainable Run 1 LoRA from {args.adapter_in}...")
    base = AutoModelForCausalLM.from_pretrained(args.model_id, quantization_config=bnb, device_map="auto", trust_remote_code=True)
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    model = PeftModel.from_pretrained(base, str(args.adapter_in), is_trainable=True)
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(dl) / args.grad_accum)
    total_steps = max(1, int(math.ceil(steps_per_epoch * args.epochs)))
    warmup = max(2, int(0.08 * total_steps))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup, num_training_steps=total_steps)

    print(f"Training {total_steps} optimizer steps ({args.epochs} epochs, eff_batch={args.micro_batch*args.grad_accum}, lr={args.lr}, warmup={warmup})...")
    model.train()
    t0 = time.time()
    step = 0
    accum_loss = 0.0
    optimizer.zero_grad()
    full_epochs = int(math.ceil(args.epochs))

    for ep in range(full_epochs):
        for bi, batch in enumerate(dl):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            accum_loss += loss.item()
            if (bi + 1) % args.grad_accum == 0 or (bi + 1) == len(dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                if step == 1 or step % 15 == 0 or step == total_steps:
                    elapsed = time.time() - t0
                    cur_lr = scheduler.get_last_lr()[0]
                    print(f"[step {step}/{total_steps}] ep={ep+1} loss={accum_loss:.5f} lr={cur_lr:.2e} elapsed={elapsed:.1f}s", flush=True)
                accum_loss = 0.0
                if step >= total_steps:
                    break
        if step >= total_steps:
            break

    args.adapter_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.adapter_out))
    tokenizer.save_pretrained(str(args.adapter_out))
    print(f"SAVED Stage-2 polished adapter -> {args.adapter_out} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
