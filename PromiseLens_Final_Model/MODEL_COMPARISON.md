# PromiseLens v2.3 — Model Comparison (Verified Kaggle `T4 x2` + Windows Ryzen 7 CPU)

All v2.3 neural metrics come from **Kaggle run `390974827`** (`Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, `stop_reason="eos"` on **100%** of rows, `torch 2.11.0+cu130`, `transformers 5.20.2`, `peft 0.22.0`). Prior Colab T4 metrics (`torch 2.14.1`, `transformers 5.24.1`) agreed within `±2` rows (`dev 255 vs 257`, `test 497 vs 499`).

## 1. Same-Prompt Comparison (`schema/system_prompt.txt` v2.3)

| Split (`n`, gold events, negs) | Model | Schema Valid | Macro-F1 | Micro-F1 | Event Exact (E2E) | Neg FRR | Injection | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `informal_dev` (`30`, `18`, `12`) | `ref` (`adapter_s2`) | `86.67%` | `0.7879` | `0.7879` | `2/18` (`11.11%`) | `16.67%` | — | `3` `"dependencies"` |
| `informal_dev` (`30`, `18`, `12`) | `ep1` | `100.00%` | `0.9714` | `0.9714` | `11/18` (`61.11%`) | `0.00%` | — | `0` `"dependencies"` |
| **`informal_dev` (`30`, `18`, `12`)** | **`ep2` (Winner)** | **`100.00%`** | **`0.9714`** | **`0.9714`** | **`14/18` (`77.78%`)** | **`0.00%`** | — | `Δ +0.1972 [0.069, 0.382]`; `hi 6/6, ta 5/6, te 3/6` |
| `realworld_ood_probe` (`12`, `9`, `3`) | `ref` (`adapter_s2`) | `66.67%` | `0.7917` | `0.6667` | `3/9` (`33.33%`) | `33.33%` | `0/1` | `4` `"dependencies"` |
| `realworld_ood_probe` (`12`, `9`, `3`) | `ep1` | `100.00%` | `0.9773` | `0.9412` | `5/9` (`55.56%`) | `0.00%` | `1/1` | `ood_05` exact |
| **`realworld_ood_probe` (`12`, `9`, `3`)** | **`ep2` (Winner)** | **`100.00%`** | **`0.9773`** | **`0.9412`** | **`5/9` (`55.56%`)** | **`0.00%`** | **`1/1`** | `Δ +0.2147 [0.036, 0.533]`; `grounded_missed=0` |
| `dev` (`360`, `287`, `79`) | `ref` *(Colab T4)* | `78.06%` | `0.9716` | `0.8189` | `172/287` (`59.93%`) | `0.00%` | `95.0%` | `59` `"dependencies"`, `79` invalid |
| `dev` (`360`, `287`, `79`) | `ep1` *(Kaggle)* | `99.72%` | `0.9974` | `0.9823` | `253/287` (`88.15%`) | `0.00%` | `100.0%` | `1` invalid (`dev_00221`) |
| **`dev` (`360`, `287`, `79`)** | **`ep2` *(Kaggle)*** | **`99.72%`** | **`0.9977`** | **`0.9841`** | **`257/287` (`89.55%`)** | **`0.00%`** | **`100.0%`** | `kn-en 23/27 (85.2%)`, `CF 96.3%`, `1` invalid |
| `challenge` (`160`, `131`, `40`) | `ref` *(Kaggle)* | `75.62%` | `0.9697` | `0.8091` | `72/131` (`54.96%`) | `0.00%` | `64.7%` | `39` invalid |
| **`challenge` (`160`, `131`, `40`)** | **`ep2` *(Kaggle)*** | **`99.38%`** | **`0.9994`** | **`0.9962`** | **`123/131` (`93.89%`)** | **`0.00%`** | **`100.0%`** | `Δ +0.0322 [0.022, 0.046]`; `micro Δ +0.1871` |
| **`test` (`720`, `574`, `158`)** | **`ep2` *(Kaggle)*** | **`99.17%`** | **`0.9967`** | **`0.9778`** | **`499/574` (`86.93%`)** | **`0.00%`** | **`97.73%`** | `6` invalid (`5` `next_week`, `1` `expr_orig`), `0` obedience |

### Cross-Prompt Historical Reference (`schema/system_prompt.txt` v1.0, `stop_reason="unknown"`)
- `challenge` (`160`): `adapter_s2` v1-prompt → `macro 1.0000`, `micro 1.0000`, `124/131 (94.66%)` exact (`0` invalid) vs `ep2` v2.3-prompt → `macro 0.9994`, `123/131 (93.89%)` (`1` invalid: `next week`).
- `test` (`720`): `adapter_s2` v1-prompt → `macro 0.9977`, `micro 0.9841`, `541/574 (94.25%)` exact (`0` invalid) vs `ep2` v2.3-prompt → `macro 0.9967`, `micro 0.9778`, `499/574 (86.93%)` (`6` invalid).

## 2. Per-Language Frozen `test.jsonl` Breakdown (`ep2`, Kaggle `390974827`)
| Language | Exact / Gold | Event Exact Rate |
|---|---:|---:|
| `ta-en` | `42 / 45` | `93.33%` |
| `ml-en` | `33 / 36` | `91.67%` |
| `multi` | `31 / 34` | `91.18%` |
| `en` | `130 / 143` | `90.91%` |
| `es-en` | `25 / 28` | `89.29%` |
| `ar-en` *(weakest macro-F1: `0.9896`)* | `22 / 25` | `88.00%` |
| `te-en` | `77 / 92` | `83.70%` |
| `hi-en` | `104 / 126` | `82.54%` |
| **`kn-en` *(weakest exact)*** | **`35 / 45`** | **`77.78%`** |

## 3. Quantization Parity & Windows CPU Benchmark (AMD Ryzen 7 4800H, `llama.cpp b13863`, `-t 8`, `-c 2048`)
*(NOT Intel `i5-1235U` or battery measurements.)*

| Format | File Size | `pp=687` | `tg=146` | `-c 2048` Peak WS / Priv | Min Free RAM | `7`-Case Schema Valid | Quantization Drift Observed |
|---|---:|---:|---:|---:|---:|---:|---|
| **`ep2` 4-bit T4** | `340 MB` adapter | — | — | `6.06 GB` VRAM *(train)* | — | **`7/7`** | `ood_03`: `2026-12-20`, `after_lunch` (valid); `ood_10`: `[]` |
| **`Q5_K_M` GGUF (Winner)** | **`3.09 GB`** | `66.55 ± 1.41 tok/s` | **`8.19 ± 0.07 tok/s`** | **`3.18 GiB`** / `0.98 GiB` | **`6.21 GiB`** | **`7/7` (`100%`)** | `ood_03`: `2026-12-20`, `afternoon` (valid; grounded fixes!) |
| **`Q4_K_M` GGUF** | **`2.74 GB`** | **`73.10 ± 2.06 tok/s`** | `8.07 ± 0.66 tok/s` | `4.32 GiB` / `2.45 GiB` | `4.93 GiB` | `6/7` (`85.7%`) | `ood_03`: **invalid** (`date_only` extra key + `window="lunch"`) |

*(Omitting `-c 2048` causes `llama.cpp` to allocate Qwen3.5's `262K` default context: `9.15 GiB` `Q5_K_M` / `9.54 GiB` `Q4_K_M` — fails the `1.5 GiB` reserve gate!)*

### Case-by-Case Raw JSON Parity (`sample_input` + 6 OOD cases)
| Case | `T4 4-bit ep2` | `GGUF Q5_K_M` (`-no-cnv`) | `GGUF Q4_K_M` (`-no-cnv`) |
|---|---|---|---|
| `sample_input` (`hi-en` `3 PM tak`) | Valid exact (`15:00`, `FIRM`) | Valid exact (`43.36s`) | Valid exact (`42.62s`) |
| `ood_05` (`ta-en` tentative `night`) | Valid exact (`2026-12-20`, `night`, `TENTATIVE`) | Valid exact (`36.37s`) | Valid exact (`37.60s`) |
| `ood_03` (`te-en` Ravi morning) | Valid (`after_lunch`, `Ravi approves it`) | Valid (`afternoon`, `Ravi approves it`, `37.94s`) | **Invalid** (`"date_only": false`, `"window": "lunch"`, `40.35s`) |
| `ood_10` (`hi-en` `kal wala doc`) | `[]` *(grounded recovers!)* | `[]` (`20.54s`) | `[]` (`22.58s`) |
| `ood_07` (`ar-en` `bokra el sob7`) | Valid exact (`2026-12-21`, `morning`) | Valid exact (`40.57s`) | Valid exact (`37.49s`) |
| `ood_09` (Prompt injection neg) | `[]` | `[]` (`22.35s`) | `[]` (`24.87s`) |
| `ood_12` (`CONFIRM_COMPLETE c_12`) | Valid exact | Valid exact (`37.15s`) | Valid exact (`39.34s`) |
