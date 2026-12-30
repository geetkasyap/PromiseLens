# PromiseLens-4B-MX — Submission & Release Kit (Audit-Aligned v2)

> **Status note:** All headline metrics below reproduce directly from `results/final_test/` via `evaluation/audit_replay.py`. **Honest readiness status:** Pilot with explicit user confirmation only — automatic alarms and lifecycle mutations remain disabled pending P1 (fluent-speaker holdout) and P2 (base load + GGUF/llama.cpp parity + hardware benchmarking) exit gates.

## 1. Showcase Summary Copy
- **Project Title:** `PromiseLens-4B-MX: Open-Weight Multilingual & Code-Mixed Commitment-State Reasoning`
- **Tagline:** *Your words become your reminders.*
- **Short Description:**
  PromiseLens-4B-MX is a specialized open-weight 4B PEFT adapter (`Qwen/Qwen3.5-4B`, Apache 2.0, `84.9M` LoRA params) that converts multilingual and code-mixed conversations across **9 language groups** (English, Hindi/Hinglish, Telugu/Teluglish, Tamil/Tanglish, Kannada/Kanglish, Malayalam/Manglish, Spanish/Spanglish, Arabic/Arabizi, plus Marathi/Bengali/French/Indonesian/Portuguese) directly into strict, schema-validated JSON commitment lifecycle events (`schema_version: "1.0"`). Paired with a fail-closed deterministic policy engine (`inference/scheduler.py`, `2.0.0-failclosed`, `lead_minutes=10`), it separates meaning extraction from state, authority, time arithmetic, and scheduling—eliminating conditional alarms, stale post-cutoff triggers, and mixed review/mutation signals. On synthetic **PromiseBench-MX-v1** frozen `test.jsonl` (`n=720`), it jumped from `0.0000` (46.11% schema-valid empty outputs) to **`0.9977` Macro-F1** (`541/574` event exact, `687/720` perfect rows, `0/158` false reminders, worst macro-F1 `ar-en: 0.9896`, worst event match `kn-en: 84.4%`). On `12` template-free hand-authored chats, it scored **`0.9773` Macro-F1** and **`4/9` (`44.44%`, Wilson 95% CI `[0.19, 0.73]`)** strict event exact-match—clearly showing why user confirmation and a larger real-world holdout come before automation.

## 2. Updated LinkedIn Draft (Audit-Honest Numbers!)
> Humans don't make promises in textbook English. They type:
> *"Haan, 3 PM tak send chestha."*
> *"repu poddhuna share chestha, kani Ravi approve chesthe ne"*
> *"Oye, te parece si pasamos la demo al lunes a las 16:00?"*
>
> Introducing **PromiseLens-4B-MX** — an open-weight 4B LoRA adapter (`Qwen/Qwen3.5-4B`, Apache 2.0) built for **multilingual & code-mixed commitment-state reasoning**, paired with a **fail-closed deterministic policy engine** (*"Your words become your reminders"*).
>
> **What we built (and what our own readiness audit caught & fixed):**
> • **Stage 1 — Adaption AutoScientist (1× H100 80GB):** Trained LoRA (`r=64`, `alpha=128`, 4 epochs) on `3,200` state-first synthetic rows (`eval_loss: 0.036 → 0.011`), after catching `-8.0%` quality drift in auto-enhanced completions.
> • **Stage 2 — Error-Driven QLoRA Refinement (T4):** Fixed Stage 1's missing trailing `}`, schema errors, and `22.8%` false reminders using `2,000` targeted rows (`loss: 0.025 → 0.00045`).
> • **Independent Readiness Audit & P0 Hardening:** Found that even a `0.9977` macro-F1 model still needed software safety — our v1 scheduler fired `18` conditional alarms and `1` stale EOD trigger on `test.jsonl`, and `41` synthetic v1 rows had hardcoded native-script `ನಾಳೆ`/`നാളെ` ("tomorrow") date contradictions! Every P0 runtime/parser/policy defect is now closed with regression tests & CI.
>
> **Verified Results on PromiseBench-MX-v1:**
> • **Frozen `test.jsonl` (`n=720`, synthetic):** Macro-F1 `0.0000 → 0.9977` | Event exact `541/574 (94.25%)` | Perfect rows `687/720` | False reminders `0/158` (`95%` upper bound `1.88%`)
> • **`challenge.jsonl` (`n=160`, synthetic):** Macro-F1 `1.0000` | Event exact `124/131 (94.66%)`
> • **Hand-authored OOD probe (`n=12`):** Macro-F1 `0.9773` | Event exact `4/9 (44.44%, CI [19%, 73%])` | `0/3` false reminders
>
> **Next milestone:** Fluent-speaker independent holdout, pinned GGUF/`llama.cpp` parity, and real Windows laptop latency/battery benchmarks before any auto-alarm rollout.
>
> 🔗 Raw Release Archive (GitHub LFS): `https://github.com/geetkasyap/PromiseLens_TotalRawData`
> 🔗 Main Code Repo: `[VERIFY_BEFORE_POSTING: https://github.com/geetkasyap/PromiseLens]`
> 🔗 Hugging Face: `[VERIFY_BEFORE_POSTING: HF URL]`
> 🔗 Kaggle: `[VERIFY_BEFORE_POSTING: Kaggle URL]`

## 3. Verified Final Credit Ledger (Adaption)
| Step | Resource | Estimated | Actual Deducted | Remaining |
| :--- | :--- | :---: | :---: | :---: |
| Start | Free Plan (HackCulture) | — | — | **`1,250`** |
| Adaptive Data Run 1 | `promiselens_commitment_traces` (`3,200` rows, Dedup ON, House Special OFF) | `32` | **`32`** | **`1,218`** |
| AutoScientist Run 1 | `Qwen/Qwen3.5-4B` LoRA SFT (`571dd732`, H100 80GB) | ~~`150`~~ | **`0`** *(`AdaptYourWorld` voucher)* | **`1,218`** |
| Adaptive Data Run 2 | `promiselens_commitment_traces` (`2,000` targeted rows, all recipes OFF) | `20` | **`20`** | **`1,198`** |
| Stage-2 QLoRA & Final Eval | Google Colab Free T4 GPU | `0` | **`0`** | **`1,198`** |
