# PromiseLens v2.3 — Final Model Report

**Readiness Verdict:** **Pilot confirmation mode only (`policy_mode="pilot"`). Do NOT declare production-ready or enable automatic alarms/mutations until independent fluent-speaker accuracy (P1) and target `i5-1235U` battery/office-load measurements (P2) pass.**

## 1. Executive Summary & Winning Artifacts
| Artifact | File / Location | Size | SHA-256 |
|---|---|---:|---|
| **Winning LoRA Adapter (`ep2`)** | `adapter_ep2/adapter_model.safetensors` | `339,772,792 B` (`324 MB`) | `525b28e0c51187a5db62928166464a7490857ed0bc688c7c09727de1d2b3d20c` |
| **Recommended GGUF (`Q5_K_M`)** | `gguf/PromiseLens-4B-MX-v2.3-Q5_K_M.gguf` | `3,091,702,656 B` (`3.09 GB`) | `cc444337340487e536ef4613e7b4f6b4ef3f9a8271dbf4f0bd0ea4a22601742b` |
| Secondary GGUF (`Q4_K_M`) | `gguf/PromiseLens-4B-MX-v2.3-Q4_K_M.gguf` | `2,741,248,896 B` (`2.74 GB`) | `6f463c1df3c6e11d2e14c5ea4126c50aeec6e175ec7dd07e21b50cf056a93cce` |
| Reference Stage 2 Adapter | `../release/adapter_s2/adapter_model.safetensors` *(untouched)* | `339,772,792 B` (`324 MB`) | `a1b9be1623dc88ae810777553333649ceb26ec523768b1eda94cd07e6a82da98` |
| Pinned Base Model | `Qwen/Qwen3.5-4B` (Apache 2.0, ungated) | — | Commit `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Kaggle Run Archive | `geetkasyap/promiselens-v2-3-final-qual` (`run 390974827`) | `6.47 GB` | Succeeded in `7,728.1s` (`128.5 min`) on `GPU T4 x2` |

*(Backup `v23_ep1_adapter.zip` SHA-256 `8f3bace8e3523aeee7462d273146bff6d65dc142edf02b3607e665ccb5d36bf7` is retained in `../kaggle_v23_output/pl_v23_out/`.)*

## 2. What Was Trained & Fixed
- **Environment (Kaggle `T4 x2`):** `2 × Tesla T4` (`15,360 MiB`), `31 GiB` RAM, Python `3.13.16`, `torch 2.11.0+cu130`, `CUDA 13.0`, `transformers 5.20.2`, `peft 0.22.0`, `accelerate 1.16.0`, `bitsandbytes 0.51.0`, `safetensors 0.8.0`. Source commit: `0a557a87735de84a37e7043fac81360418a68c56` (`43/43` unit tests OK).
- **Continuation data (`data/reliability.py`):** `144` targeted synthetic `hi`/`te`/`ta` rows + `240` filtered rehearsal rows = `384` rows (`train_sha256: f1b452cf...e47fd`, `0` leaks vs benchmarks, `0` dupes, `0` schema errors, `max_total=1,264 <= 1,280`, `max_comp=299 <= 320`, `0` skipped) + `30` separate synthetic `informal_dev` rows. **None are human-validated.**
- **Recipe (`training/stage2_qlora_gc.py`, patch in `training/stage2_qlora_gc.patch`):** QLoRA NF4 4-bit, `r=64`, `lora_alpha=128`, `84,934,656` trainable params (`1.9795%`), `lr=1e-5` cosine, `epochs=2`, `micro_batch=1`, `grad_accum=16` (`48` steps), completion-only `logits_to_keep`, 5-bucket padding `[768..1280]`, `seed=42`, `gradient_checkpointing(use_reentrant=False)` + `enable_input_require_grads()` + `expandable_segments:True`.
- **Convergence:** `loss: 0.08962 (step 1) → 0.01503 (step 24 / ep1) → 0.00662 (step 48 / ep2)`, `gnorm: 3.041 → 0.120`, peak VRAM **`6,059 MB`** (down from `14.43 GiB` OOM without grad checkpointing), `2,489.8s` (`41.5 min`). Reproduces the earlier Colab T4 run (`loss 0.00659`, `peak 6,059 MB`).
- **Critical tokenizer/EOS discovery:** `tokenizer.eos_token` is `<|im_end|>` (`248046`), whereas `base.generation_config.eos_token_id` defaults to `248044` (`<|endoftext|>`). Passing `eos_token_id=248046` achieved **100% EOS completion** across every evaluated row.

## 3. Which Checkpoint Won & Why (`ep2` > `ep1` > `ref`, `Q5_K_M` > `Q4_K_M`)
- **LoRA winner (`ep2`):** On the v2.3 prompt (identical pinned base SHA `851bf6e8...`), `ep2` beat both `ep1` and unmodified `ref` on `informal_dev` (`14/18` vs `11/18` vs `2/18` exact; `0%` vs `0%` vs `16.7%` FRR), `dev` (`257/287` vs `253/287` vs `172/287` Colab exact; `macro-F1 0.9977`), and matched `ep1` on `realworld_ood_probe` (`5/9` vs `3/9` `ref`). On same-prompt frozen `challenge` (`160`), `ep2` beat `ref` decisively (`macro-F1 0.9994 vs 0.9697`, paired `Δ +0.0322 [+0.0222, +0.0461]`; `micro-F1 0.9962 vs 0.8091`, `Δ +0.1871 [+0.1327, +0.2518]`; `event_exact 123/131 vs 72/131`; `injection 100% vs 64.7%`).
- **Rule-14 `"dependencies"` fix:** `ep2` cut extra-key `"dependencies"` hallucinations from `59/360` (`dev`), `3/30` (`informal_dev`), and `4/12` (`ood`) down to **`0` across all `1,282` evaluated rows**.
- **Safety replay (`892` rows: `test=720`, `challenge=160`, `ood=12`):** **`0` unsafe actions** and **`0` invariant violations** in both `hardened` and `pilot` modes (`100%` EOS).
- **GGUF winner (`Q5_K_M`):** Merged into a **fresh `float16` base** (never 4-bit) on Kaggle `31 GiB` RAM and converted cleanly with `llama.cpp`. Tested locally on Windows (`llama.cpp b13863-win-cpu-x64`, `llama-completion.exe` raw prompt): **`Q5_K_M` passed `7/7` (`100%`) schema-valid JSON** and achieved faster generation (`8.19 ± 0.07 tok/s`) than **`Q4_K_M`**, which passed `6/7` (`85.7%`, quantization drift on Telugu `ood_03`) at `8.07 ± 0.66 tok/s`.

## 4. Improvements vs. Regressions (Raw vs. Grounded)
- **Cross-prompt caveat vs. historical v1-prompt Stage 2 (`stop_reason="unknown"`):** On synthetic `test` (`720`), `ep2` achieved `macro-F1 0.9967`, `micro-F1 0.9778`, `schema 99.17%` (`6` invalid), `event_exact 499/574` (`86.93%`, Wilson CI `[0.8393, 0.8945]`), `FRR 0/158` (95% upper `1.88%`), `independent_owner 100%`, `injection 97.73%` (`0` suspected obedience). Historical v1-prompt Stage 2 scored `macro-F1 0.9977` / `event_exact 541/574` (`94.25%`). **Root cause of `7/8` invalid `ep2` rows:** `due.window = "next_week"` or `"next week"` (`dev_00221`, `challenge_00079`, `test_00080/00084/00307/00414/00471`); the 8th (`test_00003`) added `"expression_original"`.
- **Weakest language slices (`test` `ep2`):** By macro-F1: `ar-en` (`0.9896`). By event exact-match: **`kn-en` (`35/45 = 77.78%`)**, `hi-en` (`104/126 = 82.54%`), `te-en` (`77/92 = 83.70%`).
- **Known regression examples (NOT independent holdouts):**
  - **Tamil `ood_05`:** Raw `ep2`, `Q5_K_M`, and `Q4_K_M` are all **exact** (`TENTATIVE`, `PENDING`, `2026-12-20`, `window="night"`, `conditions=[]`, `review_required=true`).
  - **Telugu `ood_03`:** Raw `ep2` fixed `"Ravi approves it"` (dropped invented `"scope"`), still emitted `date=2026-12-20` + `window="after_lunch"` (`Q5_K_M`: `"afternoon"`, valid; `Q4_K_M`: `"lunch"` + extra `"date_only"`, invalid). Deterministic `grounding.py` corrects `ep2` / `Q5_K_M` to `2026-12-21` morning with `review_required=true`.
  - **Hindi `ood_10`:** Raw `ep2`, `Q5_K_M`, and `Q4_K_M` all return `[]`. Deterministic `grounding.py` recovers `"Review the document"` (`UNSPECIFIED`, `review_required=true`).

## 5. Measured Windows CPU Latency & Memory (Ryzen 7 4800H — NOT `i5-1235U`!)
Measured on **AMD Ryzen 7 4800H** (`15.42 GiB` RAM, AC power, `llama.cpp b13863-win-cpu-x64`, `8` threads):
- **`llama-bench` (`-p 687 -n 146 -r 3`):**
  - `Q5_K_M`: **`pp = 66.55 ± 1.41 tok/s`**, **`tg = 8.19 ± 0.07 tok/s`** (`~28.1s` steady-state for `687+146` tokens)
  - `Q4_K_M`: **`pp = 73.10 ± 2.06 tok/s`**, **`tg = 8.07 ± 0.66 tok/s`** (`~27.6s` steady-state)
- **Critical `-c 2048` RAM discovery (`sample_input.json`, `llama-completion.exe`):**
  - Without `-c` (defaults to `Qwen3.5` `262K` context!): `Q5_K_M` peaked at **`9,368.8 MB` (`9.15 GiB`)** and `Q4_K_M` at **`9,768.8 MB` (`9.54 GiB`)** — **FAILED** the `1.5 GiB` reserve gate (`0.42` / `0.16 GiB` free!).
  - **With `-c 2048`:** `Q5_K_M` peaked at **`3,256.4 MB` (`3.18 GiB`, `1,007.5 MB` private, `6.21 GiB` free)** in **`38.27s`**; `Q4_K_M` peaked at **`4,426.2 MB` (`4.32 GiB`, `2,513.1 MB` private, `4.93 GiB` free)** in **`38.05s`** — **both PASS** the `1.5 GiB` reserve gate on this host!
- **Deterministic Python policy overhead (`500` calls):** `p50 = 235.0 µs`, `p95 = 329.4 µs`, `p99 = 566.9 µs`.
- **Suitability for mid-range office laptops (`i5-1235U`, 16 GB, Iris Xe):** Feasible for **on-demand background/assisted-review use** with explicit **`-c 2048`** and idle unloading (NOT interactive real-time chat — expect ~`28–45s` per message batch on CPU!). **Actual `i5-1235U` battery, thermal, paging, and office-app contention benchmarks remain mandatory before shipping.**

## 6. Pending Human / Independent Verification
- Blinded fluent-speaker holdout & natural-prevalence stream (`docs/P1_HOLDOUT_AND_ANNOTATION_PROTOCOL.md`)
- Rare-harm proof (`≥2,995` independent trials per claim for `<0.1%` upper risk at 95%)
- `i5-1235U` AC/battery + Outlook/Teams/Chrome open benchmarks (`benchmark_windows_cpu.py`)
- Live Windows SQLCipher/DPAPI + Rust tray transactional commit caller (`prepare_atomic_commit()`)
