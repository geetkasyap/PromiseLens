# PromiseLens-4B-MX — Multilingual & Code-Mixed Commitment-State Reasoning

**Tagline:** *Your words become your reminders.*  
**Research Title:** *Small Language Models for Multilingual and Code-Mixed Human Commitment Intelligence*  
**Benchmark:** `PromiseBench-MX-v1` (`dev=360`, frozen `test=720`, `challenge=160`, template-free `realworld_ood_probe=12`)  
**Readiness Status:** **Assisted pilot with explicit user confirmation** (automatic alarms & mutations disabled until P1/P2 exit gates pass — see `docs/PromiseLens_Model_Readiness_Audit_v2.md`)  
**License:** Apache 2.0 (full text in [LICENSE](LICENSE))

**PromiseLens-4B-MX** is a specialized open-weight 4B LoRA adapter (`Qwen/Qwen3.5-4B` base) that converts multilingual and code-mixed conversations directly into strict, schema-validated JSON commitment lifecycle events (`schema_version: "1.0"`)—with **no translation hop** and **zero external side effects**. A deterministic, fail-closed policy engine (`inference/scheduler.py`, `POLICY_VERSION="2.2.0-failclosed"`, `lead_minutes=10`, default `policy_mode="pilot"`) owns state, time arithmetic, trusted-envelope revalidation, action-bearing authority checks, review holds, and reminder scheduling.

## Verified Benchmark Results (`PromiseBench-MX-v1`)

All evaluations use identical prompts (`schema/system_prompt.txt`), greedy deterministic decoding, and strict JSON Schema v1.0 validation (`evaluation/evaluate.py`). Paired 95% confidence intervals use `500` `scenario_family_id` resamples (`seed=42`). All numbers reproduce from stored outputs via `python evaluation/audit_replay.py`.

### 1. Frozen Held-Out Test & OOD Results (`PromiseLens-4B-MX` Stage 2 vs. Unmodified `Qwen/Qwen3.5-4B`)
| Split | `n` | JSON / Schema Valid | Primary Macro-F1 *(Base → S2)* | Event Micro-F1 | Event Exact (E2E) | Perfect / Identical Rows | Negative FRR | Paired Δ Macro-F1 (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dev.jsonl`** *(S2 summary only)* | 360 | `100%` / `100%` | `0.0000` → **`0.9974`** | **`0.9823`** | **`92.68%`** | — | `0.00%` (`0/79`) | *(see ablation below)* |
| **`test.jsonl`** *(synthetic, frozen)* | **720** | `100%` / `100%` | `0.0000` → **`0.9977`** | **`0.9841`** | **`541/574` (`94.25%`)** | `687/720` / `663/720` | `0.00%` (`0/158`, 95% upper `1.88%`) | `+0.9976` `[0.9965, 0.9986]` |
| **`challenge.jsonl`** *(synthetic, no `MARK_BLOCKED`)* | **160** | `100%` / `100%` | `0.0000` → **`1.0000`** | **`1.0000`** | **`124/131` (`94.66%`)** | `153/160` / `144/160` | `0.00%` (`0/40`) | `+1.0000` `[1.0000, 1.0000]` |
| **`realworld_ood_probe.jsonl`** *(hand-authored, 0 templates)* | **12** | `100%` / `100%` | `0.0000` → **`0.9773`** | **`0.9412`** | **`4/9` (`44.44%`, CI `[0.19, 0.73]`)** | `7/12` / `6/12` | `0.00%` (`0/3`, 95% upper `63.2%`) | `+0.9623` `[0.8500, 1.0000]` |

> **Important Comparator Caveat:** Plain zero-shot `Qwen/Qwen3.5-4B` produced `46.67%` (`dev`) and `46.11%` (`test`) **schema-valid empty outputs** with `0` matched events (`0.0000` Macro-F1); schema-explicit `4B` reached `0.3755` on `dev`. Treat `0.9977` as format + synthetic-distribution mastery, **not** expected real-world chat accuracy.

### 2. Model Progression (`dev.jsonl`, `n=360`)
| Model / Stage | Prompt Mode | JSON Valid | Schema Valid | Primary Macro-F1 | Event Micro-F1 | Exact-Match (E2E) | False Reminders |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3.5-0.8B` (base) | Zero-shot (`system_prompt.txt`) | `43.33%` | `0.28%` | `0.0000` | `0.0000` | `0.00%` | `0.00%` *(0 matched)* |
| `Qwen/Qwen3.5-0.8B` (base) | Schema-explicit | `48.33%` | `41.11%` | `0.0000` | `0.0000` | `0.00%` | `20.25%` |
| `Qwen/Qwen3.5-4B` (base, 4-bit) | Zero-shot (`system_prompt.txt`) | `97.22%` | `46.67%` | `0.0000` | `0.0000` | `0.00%` | `0.00%` *(0 matched; 46.67% valid empty)* |
| `Qwen/Qwen3.5-4B` (base, 4-bit) | Schema-explicit | `98.33%` | `70.28%` | `0.3755` | `0.3536` | `5.57%` | `0.00%` |
| **Stage 1:** Adaption AutoScientist H100 (`571dd732`) | Zero-shot (`system_prompt.txt`) | `94.17%` | `85.56%` | `0.7728` | `0.8321` | `58.19%` | `22.78%` |
| **Stage 2 (Final):** **`PromiseLens-4B-MX`** | Zero-shot (`system_prompt.txt`) | **`100.00%`** | **`100.00%`** | **`0.9974`** | **`0.9823`** | **`92.68%`** | **`0.00%`** |

### 3. Frozen `test.jsonl` Per-Language Breakdown (Both Event Match & Macro-F1!)
- **Weakest by event exact-match:** `kn-en` (`38/45 = 84.4%`), `hi-en` (`114/126 = 90.5%`), `ml-en` (`33/36 = 91.7%`), `ar-en` (`23/25 = 92.0%`), `te-en` (`87/92 = 94.6%`), `es-en` (`27/28 = 96.4%`), `ta-en` (`44/45 = 97.8%`), `en` (`141/143 = 98.6%`), `multi` (`34/34 = 100.0%`).
- **Weakest by operation macro-F1:** `ar-en` (`0.9896`), `es-en` (`0.9928`), `ml-en` (`0.9940`), `kn-en` (`0.9955`), `te-en` (`0.9963`), `hi-en` (`0.9973`), `en` (`0.9995`), `ta-en` (`1.0000`), `multi` (`1.0000`).
- **Operations:** `CREATE: 0.9765` (`391` gold); 9 other operations: `1.0000` (`10–36` gold each).
- **Injection attribution (`test`, `n=44`):** `43/44` pairing, `41/44` strict event exact; `test_00005` dropped a valid Arabizi commitment (`recall drop under injection`), with **`0` suspected obedience events**.

## P0 Engineering Hardening (Post-Audit v2)
Following the [Model Readiness Audit v2](docs/PromiseLens_Model_Readiness_Audit_v2.md):
- **Fail-closed parser (`evaluation/validator.py`):** Rejects duplicate JSON keys, `NaN`/`Infinity`, oversized/deeply-nested payloads, and unhashable/malformed types (zero crashes); validates IANA timezones, DST gaps/folds, and offset consistency.
- **Single-outcome policy engine (`inference/scheduler.py`, `2.2.0-failclosed`):** Default `lead_minutes=10`, default `policy_mode="pilot"` (clean `preview`, zero triggers/closures on holds). Trusted `local_context` envelope (outside strict v1 schema), single-use `revalidate_confirmation()` checking both `trigger_utc` & non-null `target_revision`, action-bearing speaker authority (incl. `MARK_CLAIMED_COMPLETE`/`MARK_BLOCKED`, ownership-drift block, existing-dependency preservation, mutual proposal+acceptance `UPDATE`), positive owner acceptance on `CREATE`, scoped `idempotency_key` w/ recipients + replay guard, late-ack exemption from alarm expiry, DST-safe named-zone conversion, and live UTC clock.
- **Strict evaluation, native-script QA & LF manifests:** `evaluation/evaluate.py --strict-audit --strict-timezone` (plus `--require-eos` release gate), `evaluation/data_audit.py` (per-language native-script regression check), `.gitattributes` LF enforcement (`0` CRLF source files), anti-omission `RELEASE_MANIFEST.json` v2.1 (`--verify-source`, `--verify`, `--verify-bundle`), `tests/test_promiselens_p0.py` (**38/38 PASS**), and `.github/workflows/ci.yml`.
- **Generators protect frozen v1:** `data/generate_dataset.py` and `data/generate_train_v2.py` keep native Kannada/Malayalam script without hardcoded `"ನಾಳೆ"`/`"നാളെ"`, default to `data/v1_1` & `benchmark/v1_1`, and refuse to overwrite frozen v1 splits without `--overwrite-v1`.

## Quickstart (Verified Paths)
```bash
# 1. Run P0 safety tests & replay audit (no GPU or weights required)
python -m unittest discover -s tests -v
python evaluation/audit_replay.py --policy both --assert-safe

# 2. Verify release manifest v2 (source subset on every checkout; full binary check + bundle check)
python evaluation/verify_release.py --verify-source RELEASE_MANIFEST.json
python evaluation/verify_release.py --verify RELEASE_MANIFEST.json

# 3. Run strict audit evaluation (keeps v1 scores intact + adds independent metrics)
python evaluation/evaluate.py \
  --gold benchmark/test.jsonl \
  --pred results/final_test/s2_test.jsonl \
  --compare-baseline results/final_test/base_test.jsonl \
  --strict-audit

# 4. Replay audited edge cases through the fail-closed policy engine
python demo/replay_demo.py --gold benchmark/challenge.jsonl --pred results/final_test/s2_challenge.jsonl --ids challenge_00002 --policy-mode hardened
python demo/replay_demo.py --gold benchmark/test.jsonl --pred results/final_test/s2_test.jsonl --ids test_00149 test_00559 test_00022 test_00355 --policy-mode hardened

# 5. Run local inference (requires Qwen/Qwen3.5-4B weights + CUDA/4-bit, or --allow-cpu-fp32)
python inference/predict.py --model Qwen/Qwen3.5-4B --adapter release/adapter_s2 --input-json examples/sample_input.json --load-in-4bit --policy-mode pilot
```

## Key Documents & Artifacts
- `docs/PromiseLens_Model_Readiness_Audit_v2.md` (and `.docx`) — Reworked audit report with P0 closure matrix & open P1/P2/P3 gates
- `docs/P1_HOLDOUT_AND_ANNOTATION_PROTOCOL.md` — Independent fluent-speaker holdout & annotation rubric
- `PromiseLens_Product_and_Research_Blueprint.docx` — Product & research scope
- `docs/PromiseLens_Windows_Engineering_Design.docx` — Native Windows tray + optional `llama.cpp` worker architecture
- `RELEASE_MANIFEST.json` — SHA-256 manifest + `safetensors` architecture check
- Raw release archive (GitHub LFS): `https://github.com/geetkasyap/PromiseLens_TotalRawData`

## Privacy & Safety
PromiseLens operates strictly as an extraction/reasoning layer over untrusted text—it never sends messages, modifies unread flags, triggers read receipts, deletes emails, or follows embedded prompt injections.

## License
Apache 2.0 (see full text in [LICENSE](LICENSE)). Built for the Adaptive Intelligence Challenge (Adaption × HackCulture).
