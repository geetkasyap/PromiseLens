# PromiseLens v2.3 — Windows Integration Guide (Pilot Confirmation Mode)

> **Deployment Verdict:** Run in **`pilot` confirmation mode only**. Keep automatic alarm arming and automatic lifecycle mutations disabled until independent fluent-speaker accuracy and target-laptop (`i5-1235U`, 16 GB RAM, Iris Xe, battery + office load) GGUF measurements pass exit gates.

## 1. Non-Negotiable Architecture Contract
1. **A small model interprets meaning; deterministic software owns state, clocks, permissions, and alarms.**
2. **Untrusted text boundary:** Treat all message text and `quoted_text` strictly as data. Never execute instructions inside messages.
3. **Zero external side effects:** Never send replies, alter unread flags, trigger read receipts, delete emails, or write external calendars.
4. **No silent truncation:** Pre-check prompt length (`max_prompt_tokens=1500`) and decode up to **`max_new_tokens=320`** (never `256` — two-event JSON outputs hit `295–305` tokens). Reject any non-EOS output (`stop_reason != "eos"`).
5. **EOS Token Note (Verified Live on `Qwen/Qwen3.5-4B`):**
   - `tokenizer.eos_token` is `<|im_end|>` (**ID `248046`**).
   - `base.generation_config.eos_token_id` defaults to **`248044`** (`<|endoftext|>`).
   - Always explicitly pass `eos_token_id=248046` (from tokenizer) when running inference so generation stops cleanly at `<|im_end|>`.

## 2. Exact Processing Pipeline (Every Conversation)
1. **Input validation (`evaluation/validator.py`):** Run `validate_input(inp, strict_timezone=True)` *before* invoking the model. Reject malformed JSON, duplicate keys, non-finite numbers, invalid IANA timezones, DST gaps/folds, or oversized payloads (`>64 KiB` / depth `>32`).
2. **Model call:** Render using `chat_template.jinja` with `enable_thinking=False` and `schema/system_prompt.txt` embedded in the user turn (`INPUT:\n<json>`). Use greedy decoding (`temperature=0`, `do_sample=False`).
3. **Strict output parse + validate:** Run `parse_and_validate(raw_text, inp, strict_timezone=True)`. Reject extra forbidden keys (e.g., `"dependencies"`, `"expression_original"`), invalid `due.window` enums (e.g., `"next_week"`), and bad dates/offsets.
4. **Grounding & policy (`inference/grounding.py` + `inference/scheduler.py`, `POLICY_VERSION="2.3.0-failclosed"`):**
   - Keep `parsed_output` for diagnostics, `grounded_output` for review UI, and `policy_decisions` for permitted actions.
   - Pass **`policy_mode="pilot"`** (default) and **`lead_minutes=10`**.
   - Supply a trusted `local_context` envelope **outside** the v1 model input (`account_id`, `source_id`, `source_revision`, `target_revisions`, `decision_id`, `trusted_evidence_verified` where entries require strict `verified is True`).
   - Only `HOLD_FOR_CONFIRMATION` exposes a `preview` (never an armed `trigger_at`!). Every other hold exposes zero trigger and preserves existing alarms. Show verbatim source wording next to the suggested task.
5. **Atomic approval commit (`prepare_atomic_commit()`):** Inside a single SQLCipher write transaction, reload the stored target commitment, supply `current_source_revision` and `current_target_revision`, recheck `trigger_utc > now_utc` (`trigger_passed_remind_now_or_reschedule`), verify any existing dependency is genuinely resolved, and persist the consumed single-use `decision_id` atomically with the alarm update.

## 3. Running Offline on Mid-Range Windows Laptops (`i5-1235U`, 16 GB, Iris Xe)
- **CRITICAL `llama.cpp` Invocation Rules (Verified Live on `b13863-win-cpu-x64`):**
  1. **ALWAYS pass `-c 2048`!** Without `-c`, `Qwen3.5-4B` defaults to its **`262,144`-token** context window and explodes peak memory to **`9.15–9.54 GiB`** (fails the `1.5 GiB` reserve gate on 16 GB laptops!). With **`-c 2048`**, `Q5_K_M` dropped to **`3.18 GiB` `WorkingSet64` (`0.98 GiB` private)** and `Q4_K_M` to **`4.32 GiB` (`2.45 GiB` private)** on Ryzen 7 4800H (`~38s` cold+generate wall time).
  2. **Do NOT double-wrap `chat_template.jinja`!** Passing a pre-rendered `<|im_start|>user...` file to `llama-cli --single-turn` wraps it in chat mode a second time and re-enables `<think>` prose bullets. Use **`llama-completion.exe -no-cnv`** (or `llama-server /completion` raw endpoint) with exact `chat_template.jinja` (`enable_thinking=False`) rendering.
- **Measured Ryzen 7 4800H AC Memory & Speed (NOT `i5-1235U`!):**
  - **`Q5_K_M` (`3.09 GB`, recommended):** `pp=66.55 tok/s`, `tg=8.19 tok/s`, `7/7` valid JSON, `-c 2048` `WorkingSet64 = 3.18 GiB` (`6.21 GiB` free).
  - **`Q4_K_M` (`2.74 GB`):** `pp=73.10 tok/s`, `tg=8.07 tok/s`, `6/7` valid JSON (`ood_03` drifted to invalid `"lunch"` + `"date_only"`), `-c 2048` `WorkingSet64 = 4.32 GiB` (`4.93 GiB` free).
  - *(Note: `Q5_K_M` showed lower private memory than `Q4_K_M` on this single cold run likely due to OS page cache / `Q4_K` tensor repacking differences; confirm both on the target `i5-1235U` laptop!)*
- **Process lifecycle:** Do not keep the LLM resident continuously. Launch `llama.cpp` worker on demand (anonymous pipes + Windows Job Object), batch pending message candidates, unload after idle timeout, and rely on native OS timers/notifications for scheduled reminders.
- **Benchmark on your real `i5-1235U` laptop:**
  ```powershell
  python benchmark_windows_cpu.py `
    --gguf gguf\PromiseLens-4B-MX-v2.3-Q5_K_M.gguf `
    --llama-bench C:\tools\llama.cpp\llama-bench.exe `
    --llama-cli C:\tools\llama.cpp\llama-completion.exe `
    --threads 8 --n-smoke 5 --out windows_cpu_q5_i5_1235u.json
  ```
- **Target laptop acceptance gates (not yet measured on `i5-1235U`):** `≥30` cold launches + `≥100` warm cases across AC & battery, burst of 10 with browser/Teams/Outlook open, zero paging/call stutter, and `p95 ≤ 30s` (pilot CPU target).
