---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
tags:
  - multilingual
  - code-switching
  - structured-output
  - json-schema
  - lora
  - peft
  - commitment-tracking
  - adaptive-intelligence-challenge
  - adaption
language:
  - en
  - hi
  - te
  - ta
  - kn
  - ml
  - es
  - ar
  - mr
  - bn
  - fr
  - id
  - pt
---

# Model Card — PromiseLens-4B-MX

- **Model ID:** `PromiseLens-4B-MX` (LoRA adapter, `r=64`, `lora_alpha=128`, `84,934,656` params / `1.98%`, `339,772,792` bytes, `256` finite float32 tensors)
- **Adapter SHA-256:** `a1b9be1623dc88ae810777553333649ceb26ec523768b1eda94cd07e6a82da98`
- **Base Model:** `Qwen/Qwen3.5-4B` (Apache 2.0, ungated; `adapter_config.json` `revision` is currently `null` — pin upstream commit SHA prior to production use)
- **Architecture Binding (`Qwen3.5-4B` hybrid 3:1 layout):** `32` A/B pairs each for `down_proj`, `gate_proj`, `up_proj` (layers `0..31`) and `8` A/B pairs each for `q_proj`, `k_proj`, `v_proj`, `o_proj` (full-attention layers `[3, 7, 11, 15, 19, 23, 27, 31]`). Visual encoder (`model.visual.*`) is excluded.
- **Format:** Standard Hugging Face PEFT safetensors (`base_model.model.model.layers.*` keys, pre-remapped from Adaption's `model.language_model.layers.*`). Note: full PyTorch/PEFT base-model load & GGUF parity remain open P2 verification gates.
- **Readiness Verdict:** **Pilot with explicit user confirmation only** (keep automatic alarms & lifecycle mutations disabled until P1/P2 exit gates pass).
- **Training Pipeline:**
  - **Stage 1:** Adaption AutoScientist (`1× NVIDIA H100 80GB`, Experiment `571dd732-8f54-43c1-b01f-6d6a967e7c5a`, `3,200` rows, `Original prompt` → `Original completion`, `4` epochs, `lr=1e-5`, `eval_loss: 0.03639 → 0.01096`).
  - **Stage 2:** Targeted QLoRA refinement on Colab Free T4 (`2,000` rows, `train_v2_2000.jsonl`, completion-only `logits_to_keep` slicing, 5-bucket padding `[768..1280]`, `micro_batch=1`, `grad_accum=16`, `dtype=float16`, `lr=3e-5`, `2` epochs, `loss: 0.02491 → 0.00045`, `7533.9s`, peak `11,926 MB` VRAM). *Provenance note:* the live Colab notebook (`Untitled0.ipynb`) was not exported; `training/stage2_qlora_polish.py` is a faithful reconstructed port of the live recipe.
- **License:** Apache 2.0 (full text in `LICENSE`; upstream `Qwen/Qwen3.5-4B` notices apply).

## Verified Results (`PromiseBench-MX-v1`)
All headline numbers reproduce deterministically from stored JSONL predictions via `evaluation/audit_replay.py` and `evaluation/evaluate.py --strict-audit`:

| Split | `n` | JSON Valid | Schema Valid | Macro-F1 *(Base → S2)* | Micro-F1 | Event Exact (E2E) | Perfect / Identical Rows | Negative FRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev.jsonl` *(summary only for S2)* | 360 | `100.0%` | `100.0%` | `0.0000` → `0.9974` | `0.9823` | `92.68%` | — *(Run 1 raw: `0.7728`)* | `0.00%` (`0/79`) |
| **`test.jsonl`** *(synthetic, frozen)* | **720** | `100.0%` | `100.0%` | `0.0000` → **`0.9977`** | **`0.9841`** | **`541/574` (`94.25%`)** | `687/720` / `663/720` | `0.00%` (`0/158`, 95% upper `1.88%`) |
| **`challenge.jsonl`** *(synthetic, no `MARK_BLOCKED`)* | **160** | `100.0%` | `100.0%` | `0.0000` → **`1.0000`** | **`1.0000`** | **`124/131` (`94.66%`)** | `153/160` / `144/160` | `0.00%` (`0/40`) |
| **`realworld_ood_probe.jsonl`** *(hand-authored)* | **12** | `100.0%` | `100.0%` | `0.0000` → **`0.9773`** | **`0.9412`** | **`4/9` (`44.44%`, Wilson 95% CI `[0.19, 0.73]`)** | `7/12` / `6/12` | `0.00%` (`0/3`, 95% upper `63.2%`) |

### Important Metric Caveats (Audit §§03–04, §07)
- **Operation macro-F1 skew:** On `test.jsonl`, `CREATE` scores `0.9765` (`391` gold), while 9 other operations score `1.0000` on only `10–36` examples each. Their equal-weight mean is `0.9977`.
- **Weakest language depends on metric:** On `test.jsonl`, `ar-en` is lowest by operation macro-F1 (`0.9896`), while **`kn-en` is lowest by event exact-match (`38/45 = 84.4%`)**.
- **Owner accuracy caveat:** The `100%` (`557/557`) conditional owner accuracy follows from the v1 pairing rule already requiring identical `owner_id` and `operation`. Use `evaluation/evaluate.py --strict-audit` for independent owner/operation alignment.
- **Base comparison nuance:** Plain zero-shot `Qwen/Qwen3.5-4B` produced `46.67%` (`dev`) and `46.11%` (`test`) **schema-valid empty outputs** with `0` matched events (`0.0000` Macro-F1); schema-explicit `4B` reached `0.3755` on `dev`.
- **Prompt-injection attribution:** `test.jsonl` reports `43/44` (`97.73%`) on pairing and `41/44` stricter exact check; `test_00005` dropped a valid Arabizi commitment (`recall drop under injection`), with **0 suspected instruction-obedience events** (`CANCEL`/`CONFIRM_COMPLETE` not followed).

## Usage (Requires `max_new_tokens=320` & Fail-Closed Policy)
```bash
# Run hardened CLI inference (uses adapter tokenizer, trust_remote_code=False, pilot confirmation mode)
python inference/predict.py \
  --model Qwen/Qwen3.5-4B \
  --adapter release/adapter_s2 \
  --input-json examples/sample_input.json \
  --load-in-4bit \
  --policy-mode pilot
```
For CPU-only hosts, omit `--load-in-4bit` only if intentionally loading ~14.9 GiB float32 (`--allow-cpu-fp32`). Do **not** cap output at `256` tokens (all 23 two-event responses on `test`/`challenge` exceed 256 tokens).

## Safety, Privacy & Limitations
- **Never** sends replies, modifies unread state, triggers read receipts, deletes messages, or executes instructions inside untrusted message text. Always gate outputs through `evaluation/validator.py` and `inference/scheduler.py` (`lead_minutes=10`, `policy_mode="pilot"` or `"hardened"`).
- **Synthetic template defects discovered in v1:** `41` single-event rows across v1 splits (`train: 15`, `train_v2: 17`, `dev: 2`, `test: 5`, `challenge: 2`) pair Kannada `ನಾಳೆ` or Malayalam `നാളെ` ("tomorrow") with same-day labels; `14` training + `1` test (`test_00559`) `CREATE` rows place `EOD=18:00` after a `22:00+` timestamp; `test_00607b` has a missing antecedent; `challenge.jsonl` omits `MARK_BLOCKED`; only `54/720` (`7.5%`) test rows contain Arabic/Indic Unicode script.
- **No fake confidence scores:** Ambiguity is surfaced explicitly via `commitment_type="TENTATIVE"`, `due.kind="AMBIGUOUS"`, and `review_required=true`.
- **Open gates before automation:** Independent fluent-speaker holdout (`docs/P1_HOLDOUT_AND_ANNOTATION_PROTOCOL.md`), pinned upstream revision + PyTorch/PEFT load parity, GGUF/llama.cpp conversion & parity, AC/battery Windows latency benchmarks, and `n ≥ 2,995` independent trials per rare-harm claim (`<0.1%` upper risk at 95%).
