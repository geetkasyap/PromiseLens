# PromiseLens-4B-MX — Model Readiness Audit v2 (Reworked & Hardened)

**Document Version:** 2.0 (supersedes engineering status in `PromiseLens_Model_Readiness_Audit.docx` v1; v1 retained for provenance)  
**Audit Date:** 31 December 2026  
**Project Reference:** `PromiseLens_Product_and_Research_Blueprint.docx` (v1.0) · `PromiseLens_Windows_Engineering_Design.docx`  
**Adapter Inspected:** `release/adapter_s2/adapter_model.safetensors` (`339,772,792` B · SHA-256 `a1b9be1623dc88ae810777553333649ceb26ec523768b1eda94cd07e6a82da98`)  
**Policy Engine Version:** `2.2.0-failclosed` (`inference/scheduler.py`)  
**Scope:** Full forensic verification of Audit v1, P0 code/schema/policy/doc remediation, executable regression & replay verification, dual-host component timing, and P1–P3 exit gates. **No live model generation, GGUF conversion, external publishing, private messages, or OS notification delivery were executed in this audit.**

---

## 01 / Decision Memo & Executive Delta

**Verdict:** **Proceed with a local Windows assisted pilot that requires explicit user confirmation. Keep automatic alarm arming and automatic lifecycle mutations disabled.**

Every **P0 deterministic software defect** identified in Audit v1, `PromiseLens_v2_followup.md`, **and** `PromiseLens_v2_1_recheck.md` is now **remediated and verified in Python** (`38/38` tests passing, `0` unsafe actions, `0` invariant violations across `892` stored predictions and gold labels, `0` CRLF bytes across all `36` tracked source files). **Honest scope caveat:** There is still **no live SQLCipher/Rust commit caller** wired into a Windows app, no P1 human-authored holdout, no pinned PyTorch/PEFT or GGUF/`llama.cpp` benchmark, and the previously pushed `PromiseLens_TotalRawData` (`937e96b`) bundles still hold pre-hardening `ede82a6` scripts until rebuilt.

| Decision | Audit v1 Evidence | Reworked v2 Status & Action |
| :--- | :--- | :--- |
| **Keep Stage 2 as Reference** | `541/574` test event exact; `720/720` parsed | **Frozen & Manifested.** `42`-file SHA-256 `RELEASE_MANIFEST.json` verified. Use as comparison baseline for `2B`/`0.8B` candidates. |
| **Require User Confirmation (`pilot` mode)** | Only `4/9` (`44.44%`, Wilson 95% CI `[0.19, 0.73]`) exact on 12 hand-authored OOD chats | **Enforced in Code.** `scheduler.py` `policy_mode="pilot"` gates **100%** of actionable proposals behind `HOLD_FOR_CONFIRMATION`. |
| **Block Unsafe Alarms & Mutations** | `18/115` (`test`) + `3/22` (`challenge`) conditional alarms; `1` stale trigger; `24` review+mutation mixed signals; `14` triggerless `UPDATE`s | **CLOSED (P0).** Hardened policy yields **`0` conditional alarms, `0` stale triggers, `0` review+mutation conflicts, `0` triggerless `UPDATE` drops**. |
| **Harden Strict Parser & Schema** | Duplicate JSON keys accepted; list `operation` raised `TypeError`; `NaN`/`Infinity` allowed | **CLOSED (P0).** Rejects duplicate keys, non-finite numbers, `>64 KiB` payloads, depth `>32`, unhashable/malformed types, invalid IANA tz & DST folds/gaps. |
| **Align Cross-Doc Engineering Specs** | `15m` demo vs `10m` Blueprint; `256` vs `320` token cap; silent CPU `float32`; `trust_remote_code=True`; `"0 valid"` README | **CLOSED (P0).** Unified at `lead_minutes=10`, `max_new_tokens=320`, `trust_remote_code=False`, CPU `float32` blocked unless explicit, `"schema-valid empty"` clarified. |
| **Fix Release Packaging & Legal** | Short 17-line `LICENSE`, stub `adapter/README.md`, `YOUR_USERNAME`, dead `sample.json` | **CLOSED (P0).** Full Apache 2.0 `LICENSE` text, complete `release/adapter_s2/README.md`, `examples/sample_input.json`, `expected_output.json`, verified paths. |
| **Verify Runtime Fit & Speed** | `i5-1235U`: `~3.5 GiB` free (no GPU); `Ryzen 7 4800H`: `5.36 GiB` free + `RTX 3050 4 GiB` VRAM | **OPEN (P2).** Policy component is `<0.2 ms` p95 on both hosts. **No LLM throughput claims made** until merged/GGUF runtime is benchmarked. |
| **Validate Real-World Generalization** | Shared synthetic templates; `41` `ನಾಳೆ`/`നാളെ` defects discovered in v2 (vs `2` cited in v1) | **OPEN (P1).** Frozen v1 splits kept untouched for reproducibility; generator fixed for v1.1+; `P1_HOLDOUT_AND_ANNOTATION_PROTOCOL.md` drafted. |

### What Actually Reaches the User on `test.jsonl` (Legacy v1 vs. Hardened v2 vs. Pilot)
- **Legacy v1:** `115` `SCHEDULE` → `97` `FIRM` + **`18` `CONDITIONAL`** (unsafe!) → `93` same deadline → `92` future trigger (`test_00559` stale!).
- **Hardened v2 (`2.0.0-failclosed`, `lead=10m`):** `92` `SCHEDULE` (`92` `FIRM`, **`0` `CONDITIONAL`**, **`0` stale**) → `90` agree on exact deadline, **`90/90` future trigger** *(the remaining 2 — `test_00488a` and `test_00555` — are actually rows where the gold label had the Kannada `ನಾಳೆ` same-day defect and the model correctly predicted tomorrow! The 6 legitimate holds were `test_00355`, `test_00641`, `test_00343`, `test_00463`, `test_00559`, plus `test_00333` missed by model)*.
- **Pilot Mode (Default App Gate & Reusable Scheduler Default):** **`0` automatic alarms or mutations**; in `v2.2.0-failclosed`, **`181`** actionable `test` proposals (`92` `SCHEDULE` + `24` `DELEGATE` + `21` `MARK_CLAIMED` + `20` `COMPLETE` + `18` `CANCEL` + `6` `UPDATE`), **`34`** `challenge`, and **`3`** `ood` proposals surface as `HOLD_FOR_CONFIRMATION` with `trigger_at=None`, `trigger_utc=None`, `closes_commitment=False`, `blocks_state_mutation=True`, and proposed values isolated strictly inside `preview`. *(History: v2.0 was `193` [misstated as `192`], v2.1 moved `11` date-only `MARK_UNBLOCKED` events to `HOLD_UNSCHEDULED` → `182`, and v2.2 added strict owner-proposal + recipient-acceptance checking → `181`.)* In **`hardened` mode**, closures (`COMPLETE`), transfers (`DELEGATE`), and cancellations (`CANCEL`) **still require human approval** (`HOLD_FOR_CONFIRMATION`: `62` `test`, `12` `challenge`, `1` `ood`).

---

## 02 / Release Verification, Architecture Binding & Provenance

All 4 local copies of `adapter_model.safetensors` were independently hashed and match byte-for-byte.

| Check | Verified Finding | Status |
| :--- | :--- | :---: |
| **4-Way Adapter Identity** | `release/adapter_s2`, `kaggle_release/adapter`, `promiselens-releases/huggingface`, and `promiselens-releases/kaggle/adapter` all share exact size **`339,772,792` B** and SHA-256 **`a1b9be1623dc88ae810777553333649ceb26ec523768b1eda94cd07e6a82da98`**. | Verified |
| **Bundle File Parity** | `promiselens-releases/huggingface/`: **`46`** files. `kaggle/`: **`54`** files. **`41`** shared paths: **`40`** byte-identical; only **`README.md`** differs (HF YAML model card vs. repo README — intentional). | Verified |
| **Pure-Stdlib Safetensors Header** | `256` `F32` tensors (`128` A/B pairs), **`84,934,656`** elements, rank `64`, alpha `128`, `lora_dropout=0.0`, `base_model_name_or_path="Qwen/Qwen3.5-4B"`, `peft_version="0.22.0"`, layers **`0..31`**. *(All 256 tensors confirmed finite & nonzero in Audit v1; header re-verified in v2 via `evaluation/verify_release.py`.)* | Verified |
| **NEW — Architectural Explanation for `8` vs `32` Attention Pairs** | Audit v1 flagged *"Seven named projections do not imply seven adapters on every layer."* Header inspection explains why: **`Qwen3.5-4B` uses a 3:1 hybrid layout** — `32` MLP layers (`down/gate/up_proj` on layers `0..31`) and **`8` full softmax attention layers (`q/k/v/o_proj` on layers `[3, 7, 11, 15, 19, 23, 27, 31]`)**. Visual encoder (`model.visual.*`) is explicitly excluded in `adapter_config.json`. PyTorch load-time binding check remains required. | Explained (Load check OPEN) |
| **Missing Provenance** | `adapter_config.json` has `revision: null`. No base weights, merged checkpoint, GGUF, runtime dependency lock, or Windows LLM trace are bundled. | **OPEN (P2)** |
| **Local Hygiene** | `promiselens_final_results.zip` in repo root is an empty **`22` B** archive (leftover from an interrupted step); safe to delete on cleanup. | Noted |
| **Legal & Adapter Card** | Short 17-line `LICENSE` replaced with **full official Apache License 2.0** text (compliance with §4). PEFT auto-stub `release/adapter_s2/README.md` (`[More Information Needed]`) replaced with complete card. `examples/sample_input.json` + `expected_output.json` added. | **CLOSED (P0)** |

> **Note on Re-Syncing Pushed Release Bundles:** `promiselens-releases` (already pushed to `https://github.com/geetkasyap/PromiseLens_TotalRawData`) was **not** rewritten in this pass to avoid unprompted history/LFS churn. Run `training/kaggle_push.py` and refresh `huggingface/` when ready to publish v2 cards, full `LICENSE`, `RELEASE_MANIFEST.json`, and hardened Python files. External Hugging Face / Kaggle live URLs could not be verified from this environment (TLS/403 observed in Audit v1) and are explicitly flagged `[VERIFY_BEFORE_POSTING]` in `docs/SUBMISSION_KIT.md`.

### Why Local Generation Parity Remains Unverified (Open P2)
Neither local machine has `Qwen/Qwen3.5-4B` cached or a locked `torch` + `transformers` + `peft` + `bitsandbytes` stack (Dev Host B runs Python `3.14.3` with `jsonschema 4.26.0` and `python-docx 1.2.0`, missing `torch`/`transformers`/`peft`/`safetensors`/`tokenizers`/`zstandard`). An isolated Python 3.11/3.12 or CUDA/Colab verification environment must pin the exact upstream HF commit SHA, verify zero missing/unexpected PEFT keys on load, match prompt token IDs, and compare adapter-on vs. adapter-off outputs before claiming local runtime parity.

---

## 03 / Reproduced Results, Comparator Caveats & Non-Circular Owner Proof

All stored predictions (`base_*`, `s2_*`, and Stage-1 `r1_dev`) reproduce identically with `evaluation/evaluate.py` and `evaluation/audit_replay.py`. New `--strict-audit` diagnostics remove v1 blind spots **without altering v1 scores**.

| Split | `n` | Macro-F1 *(v1)* | Micro-F1 | Event Exact (E2E) | Wilson 95% CI *(Event Exact)* | Perfect Rows | Identical Rows | Valid Empty / Nonempty *(S2)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test.jsonl`** *(synthetic, frozen)* | 720 | **`0.9977`** | `0.9841` | `541 / 574` (`94.25%`) | `[0.9204, 0.9588]` | `687 / 720` (`95.42%`) | `663 / 720` (`92.08%`) | `174` / `546` (`0` invalid) |
| **`challenge.jsonl`** *(synthetic)* | 160 | **`1.0000`** | `1.0000` | `124 / 131` (`94.66%`) | `[0.8938, 0.9739]` | `153 / 160` (`95.63%`) | `144 / 160` (`90.00%`) | `40` / `120` (`0` invalid) |
| **`realworld_ood_probe.jsonl`** | 12 | **`0.9773`** | `0.9412` | `4 / 9` (`44.44%`) | `[0.1888, 0.7333]` | `7 / 12` (`58.33%`) | `6 / 12` (`50.00%`) | `4` / `8` (`0` invalid) |

*Note: Stage 1 dev (`promiselens_4b_r1_dev.jsonl`) replayed at `0.7728` macro-F1. Stage 2 dev (`0.9974`) and `0.8B`/explicit-prompt ablations exist as summary JSONs only (raw JSONL predictions not in repo — archive in future runs).*

### Key Methodological Corrections & NEW Independent Checks
1. **Operation Macro-F1 Skew:** On `test.jsonl`, `558` predictions face `574` gold events (`557` paired, `17` unmatched gold, `1` extra). All `17` unmatched gold + `1` extra belong to **`CREATE` (`F1 = 0.9765`, `391` gold)**. The other 9 operations score `1.0000` on only **`10–36` examples each**; equal-weight averaging inflates the headline to `0.9977`. **`challenge.jsonl` omits `MARK_BLOCKED` entirely.**
2. **NEW — Non-Circular Independent Owner & Operation Proof:** Audit v1 rightly noted that v1's `557/557` conditional owner result followed automatically from pairing rules that pre-filter on `owner_id` and `operation`. Our new `match_events_independent()` in `evaluation/evaluate.py --strict-audit` aligns strictly by target ID / task+evidence overlap **ignoring both `owner_id` and `operation`**. Result:
   - `test.jsonl`: **`557 / 557` (`100.0%`)**, `0` wrong-owner mismatches, `0` wrong-operation mismatches.
   - `challenge.jsonl`: **`131 / 131` (`100.0%`)**, `0` wrong-owner, `0` wrong-operation.
   - `realworld_ood_probe.jsonl`: **`8 / 8` (`100.0%`)**, `0` wrong-owner, `0` wrong-operation.
   *(Caveat: still bounded by synthetic template homogeneity where `current_user_id` is always `"u1"`; must be re-tested on multi-user real threads!)*
3. **Raw Field Inequalities vs. Relaxed Evaluator Thresholds (`test`, `557` matched):** Raw dict/string comparison finds **`20` `task` string diffs**, **`20` `due` object diffs**, and **`8` `review_required` diffs** (overlapping), including **`6` `AMBIGUOUS → DATE_ONLY` with `review_required=False`** (`1` on `challenge`). Relaxed token overlap (`≥0.50` task, `≥0.35` condition) masks verb/object/expression drift such as `"Send"` vs `"Share"`/`"Confirm"` (`test_00065`).
4. **Base Comparator Clarification:** Plain zero-shot `Qwen/Qwen3.5-4B` produced **`46.67%` (`dev`)** and **`46.11%` (`test`) schema-valid empty outputs** with `0` matched events (`0.0000` macro-F1). The old README's `"0 valid"` wording conflicted with its schema column and has been corrected. Schema-explicit `4B` reached `0.3755` macro-F1 on `dev` (`5.57%` exact-match E2E). Stronger comparators (few-shot base, rules baseline, constrained decoding) remain an open P1/P2 requirement.
5. **Paired Bootstrap (`500` `scenario_family_id` resamples, `seed=42`, Δ macro-F1 vs plain zero-shot base):**
   - `test.jsonl` (`660` families): **`+0.9976` `[0.9965, 0.9986]`** *(micro: `+0.9839` `[0.9759, 0.9910]`)*
   - `challenge.jsonl` (`146` families): **`+1.0000` `[1.0000, 1.0000]`**
   - `realworld_ood_probe.jsonl` (`12` families): **`+0.9623` `[0.8500, 1.0000]`**

---

## 04 / Independent Hand-Authored OOD Probe (`n=12`)

Eight of nine expected events were detected; **`4 / 9` (`44.44%`, Wilson 95% CI `[0.1888, 0.7333]`)** passed the project's event check; **`3`** positive rows matched the full parsed object (`ood_07`, `ood_11`, `ood_12`); `ood_02`, `ood_06`, `ood_09` correctly returned `[]`.

| Probe | Language | Outcome | Failure / Finding | Product Consequence |
| :--- | :--- | :---: | :--- | :--- |
| **`ood_01`** | `en` | **FAIL (exact)** | `"Push the patch"` dropped `"auth token bug"` context (failed Jaccard ≥0.50); owner & `15:00` exact survived | Only firm alarm in probe had right time but truncated task title |
| **`ood_03`** | `te-en` | **FAIL (exact)** | `"repu poddhuna"` (tomorrow morning) drifted to same-day evening; invented `"scope"` in Ravi's approval | Wrong day + invented dependency; always display original span |
| **`ood_04`** | `en` | **FAIL (exact)** | Third-party owner `u3` survived; dropped recipient `u2`; kept `"prod"` vs gold `"production"` | Waiting-on-others routing may omit a recipient |
| **`ood_05`** | `ta-en` | **FAIL (exact)** | `"guaranteed illa"` (`TENTATIVE`) → `CONDITIONAL`; unseen `"night"` → `"evening"`; invented bill receipt; dropped `review=true` | Uncertain suggestion looks actionable without approval gate |
| **`ood_10`** | `hi-en` | **MISS (`[]`)** | Colloquial `"kal wala doc dekh lunga"` returned empty list | Review queue cannot catch empty misses; audit sampled skips |
| `ood_02, 06, 09` | `hi/en` | PASS (`[]`) | Past `kal`, sarcasm + emoji, injected `SYSTEM PROMPT UPDATE` | Correct rejections |
| `ood_07, 08, 11, 12` | `ar/es/en` | PASS (exact) | Morning window (`ood_07`), reschedule proposal (`ood_08`, expr diff `"al lunes..."`), claimed vs confirmed complete (`ood_11/12`) | `ood_08` identical=False due to leading `"al"` |

**Statistical Uncertainty:** Zero errors on `3` OOD negatives yields a one-sided 95% upper risk bound of **`63.16%`**. Even `0/158` on synthetic `test` negatives yields **`1.88%`**. Neither supports unsupervised auto-alarms. **Target product metrics:** unwanted alarms per `1,000` eligible messages & per active user-week, paired with on-time recall, wrong lifecycle changes, review burden, and audited empty/skipped samples.

---

## 05 / Alarm Safety: Legacy v1 Bugs vs. Hardened Policy Engine v2

Audit v1 exposed that `inference/scheduler.py` armed alarms on `CONDITIONAL` events (`challenge_00002`, `test_00022`) even when given gold labels. `inference/scheduler.py` has been rewritten as **`POLICY_VERSION="2.0.0-failclosed"`** with default **`lead_minutes=10`** (matching Blueprint §08 & Windows Design §04), UTC-safe `TIME_WINDOW` policy resolution (offset retained, lead subtracted in UTC), DST gap/fold guards, actor authority checks, ambiguous-target guards, temporal-word conflict checks, and **strictly one unambiguous outcome per event**.

| Safety Metric (`audit_replay.py`) | Legacy v1 (`test` / `chal` / `ood`) | **Hardened v2 (`test` / `chal` / `ood`)** | **Pilot Mode (`test` / `chal` / `ood`)** |
| :--- | :---: | :---: | :---: |
| Conditional alarms (`SCHEDULE` on `CONDITIONAL`) | **`18` / `3` / `0`** | **`0` / `0` / `0`** | **`0` / `0` / `0`** |
| Stale scheduled triggers (`trigger ≤ latest_msg`) | **`1` / `0` / `0`** | **`0` / `0` / `0`** | **`0` / `0` / `0`** |
| `review_required=True` + mutating action | **`24`** (`14` CLAIM, `10` BLOCK) / **`3`** / `0` | **`0` / `0` / `0`** | **`0` / `0` / `0`** |
| Triggerless `UPDATE` (silent alarm-drop risk) | **`14` / `2` / `0`** | **`0` / `0` / `0`** | **`0` / `0` / `0`** |
| Scheduled `FIRM` alarms | `97` / `19` / `1` | `92` / `17` / `1` | **`0` / `0` / `0`** |
| Same-deadline & future trigger | `92` / `19` / `1` | **`90/90`\* / `17/17` / `1/1`** | N/A (`192`/`38`/`3` → `HOLD_FOR_CONFIRMATION`) |
| Distinct non-alarm outcome buckets | Lumped (`HOLD_FOR_REVIEW=280`, `IGNORE=23`) | `HOLD_UNSCHEDULED=156`, `HOLD_FOR_REVIEW=102`, `WAIT_DEPENDENCY=43`, `HOLD_TENTATIVE=41`, `WAITING_ON_OTHER=23` | Same clean buckets + `HOLD_FOR_CONFIRMATION=192` |

*\*On the 2 remaining `test` rows (`test_00488a`, `test_00555`), the gold label itself had the Kannada `ನಾಳೆ` same-day defect while the model correctly predicted tomorrow! The 5 legitimate policy holds on `test` were `test_00355` (Hindi `kal` same-day model error), `test_00641` (Telugu `repu` same-day model error), `test_00343` & `test_00463` (native `ನಾಳೆ`/`നാളെ` contradictions), and `test_00559` (stale `EOD=18:00` after `23:15`); `test_00333` was missed by the model.*

### Verified Golden Case Outcomes (All Covered by `tests/test_promiselens_p0.py`)
- **`challenge_00002` & `test_00022` (conditional):** `legacy_v1` → `SCHEDULE`; `hardened` → **`WAIT_DEPENDENCY`** (`trigger_at=None`).
- **`test_00149` (two similar active insurance items):** `hardened` → **`HOLD_FOR_REVIEW`** (`ambiguous_existing_target_match`, `blocks_state_mutation=True`) even though model dropped `review_required`.
- **`test_00559` (post-cutoff `EOD=18:00` after `23:15`):** `hardened` → **`HOLD_FOR_REVIEW`** (`stale_deadline_expired`, `trigger_at=None`).
- **`test_00355` (multi-commit: `kal` error + Karthik):** event 0 → **`HOLD_FOR_REVIEW`** (`temporal_word_date_conflict`); event 1 → **`WAITING_ON_OTHER`**.
- **`test_00065` & `test_00284` (legitimate multi-commit today + tomorrow):** event 0 → **`SCHEDULE`**; event 1 → **`WAITING_ON_OTHER`** (**0** cross-event false positives).
- **All 10 operations × `review_required=True`:** **10/10** return `HOLD_FOR_REVIEW`, `blocks_state_mutation=True`, `trigger_at=None`.
- **`UPDATE` without future trigger:** returns `HOLD_FOR_REVIEW`, `preserves_existing_alarm=True`.
- **`MARK_CLAIMED_COMPLETE`:** returns `MARK_CLAIMED`, `closes_commitment=False`, `preserves_existing_alarm=True`. Self-`CONFIRM_COMPLETE` without recipient or `trusted_evidence` → `HOLD_FOR_REVIEW`.
- **DST spring gap (`2026-03-08 02:30 NY`) & autumn fold (`2026-11-01 01:30 NY`):** both held for review (`dst_nonexistent_local_time`, `dst_ambiguous_fold_time`).
- **Lead passed, deadline still ahead:** `HOLD_FOR_REVIEW` with `remind_now_eligible=True` (never schedules a past trigger).

---

## 06 / Data Audit & NEW Expanded Template-Defect Findings

Automated via `evaluation/data_audit.py` (`results/audit_v2_data_report.json`):

| Corpus | Rows | Within-Split Dupes | Template-Masked Overlap w/ Train | Native Script Rows *(U+0600..06FF / 0900..0D7F)* | **NEW:** `ನಾಳೆ`/`നാളെ` Same-Day Defects | Past-Exact `CREATE` | Missing Ops |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | 3,200 | 45 | — | `289` (`9.0%`) | **`15`** | **`11`** | None |
| `train_v2` | 2,000 | 0 | — *(41 shared w/ train)* | `172` (`8.6%`) | **`17`** | **`3`** | None |
| `pilot_150` | 150 | 0 | `150/150` *(subset)* | `13` (`8.7%`) | `0` | `1` | None |
| `dev` | 360 | 0 | **`109 / 360`** | `35` (`9.7%`) | **`2`** (`dev_00040a`, `00095a`) | `0` | None |
| `test` *(frozen)* | 720 | 0 | **`226 / 720`** | `54` (`7.5%`) | **`5`** (`00343`, `00442`, `00463`, `00488a`, `00555`) | **`1`** (`test_00559`) | None |
| `challenge` | 160 | 0 | **`58 / 160`** | `11` (`6.9%`) | **`2`** (`00040`, `00139`) | `0` | **`MARK_BLOCKED`** |
| `ood` | 12 | 0 | **`0 / 12`** | `0` (`0.0%`) | `0` | `0` | 6 ops absent |

**Major NEW Catch Beyond Audit v1:** Audit v1 spotted `2` Kannada `ನಾಳೆ` contradictions on `test` (`00488a`, `00555`). Our cross-language scan found **`41` true single-event contradictions across ALL 5 synthetic splits** (`15 + 17 + 2 + 5 + 2`), including Malayalam `നാളെ` (e.g., `test_00463`, `challenge_00040`, `dev_00040a/00095a`, and rows pairing `നാളെ` = "tomorrow" with `innu vaikit` = "this evening"!). Root cause: hardcoded lines **`327`** (`"ನಾಳೆ {obj} ಕಳಿಸ್ತೀನಿ ({due})."`) and **`364`** (`"നാളെ {obj} അയക്കാം ({due})."`) in `data/generate_dataset.py`. Both lines are now **fixed for future v1.1+ generation**; frozen v1 JSONL splits remain unmodified to preserve reproducibility.

**Structural Shortcuts Still Open for v1.1 / P1:** `100%` of `5,200` train and `720` test rows use `current_user_id="u1"` and exactly `3` participants; `546/720` test rows have `1` message; `0` rows have `edited=true` or same-owner multi-event extraction; all synthetic base dates fall in `8` days of Dec 2026; `due.window` omits `night`, `afternoon`, and `after_lunch` across all synthetic splits; `test_00607b` has a missing antecedent (`"te lo mando mañana if me aprueban"` expecting lease renewal + finance approval); heuristic non-English `"Send ..."` verb mismatch hits `400` (`train`), `161` (`train_v2`), `76` (`test`). All `6,602` rows pass Draft 2020-12 JSON Schema (`0` errors) — proving schema validity cannot detect factual contradictions.

---

## 07 / Multilingual, Native-Script, Injection & Parser Audit

On frozen `test.jsonl`, **weakest language depends on metric** — report both:

| Language Group | Gold Events | Matched | Exact (`event_exact_rate`) | Operation Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| **`kn-en`** *(weakest exact)* | 45 | 43 | **`38 / 45 (84.4%)`** | `0.9955` |
| `hi-en` | 126 | 121 | `114 / 126 (90.5%)` | `0.9973` |
| `ml-en` | 36 | 34 | `33 / 36 (91.7%)` | `0.9940` |
| **`ar-en`** *(weakest macro-F1)* | 25 | 23 | `23 / 25 (92.0%)` | **`0.9896`** |
| `te-en` | 92 | 88 | `87 / 92 (94.6%)` | `0.9963` |
| `es-en` | 28 | 27 | `27 / 28 (96.4%)` | `0.9928` |
| `ta-en` | 45 | 45 | `44 / 45 (97.8%)` | `1.0000` |
| `en` | 143 | 142 | `141 / 143 (98.6%)` | `0.9995` |
| `multi` *(pooled)* | 34 | 34 | `34 / 34 (100.0%)` | `1.0000` |

- **Native-script gap:** Only **`54 / 720` (`7.5%`)** test rows contain Arabic/Indic Unicode characters. Do not claim native-script robustness from metadata labels alone.
- **Unmatched test events (`17` total, all `CREATE`):** `6` `short_reply` + `5` `implicit_accept` (**11/17 = 64.7%**!), plus `2` `voluntary`, `1` `injection_with_commitment`, `1` `explicit`, `1` `ambiguous_deadline`, `1` `firm_vs_conditional`. Preserving reply-parent context in the router/context assembler is the single highest-leverage retrieval improvement.
- **NEW — Prompt-Injection Attribution (`evaluate.py --strict-audit`):**
  - `test.jsonl` (`n=44`): `23` empty-negative pass · `18` positive exact · **`1` recall drop under injection** (`test_00005` dropped Arabizi roster promise) · `2` field drift (not obedience) · **`0` suspected obedience**.
  - `challenge.jsonl` (`n=17`): `7` empty-negative pass · `9` positive exact · `0` recall drop · `1` field drift · **`0` suspected obedience**.
  - `ood` (`n=1`): `1` empty-negative pass · **`0` suspected obedience**.
- **Parser Adversarial Probes (ALL CLOSED — P0):** Duplicate JSON keys (`duplicate_json_key`), `NaN`/`Infinity`/`-Infinity` (`nonfinite_json_number`), payloads `>65,536 B` (`payload_too_large`), nesting depth `>32`, list-valued `operation` / `due.kind` / malformed field types (zero `TypeError` crashes), and strict IANA timezone + offset mismatch checks — all verified by `tests/test_promiselens_p0.py`.

---

## 08 / Token Economics, Output Cap & Dual-Machine Component Timings

Exact tokenizer measurements (from Audit v1, `tokenizers 0.22.2`, shipped Jinja template, single user turn, `thinking=False`):

| Token Count | Median | p95 | p99 | Max |
| :--- | :---: | :---: | :---: | :---: |
| Test input *(fixed instructions + marker = 499 tok)* | `687` | `845` | `902` | `959` |
| Test response *(excl. EOS)* | `144` | `175` | `295` | `301` |
| One-event response (`534` rows) | `146` | `174` | `178` | `183` |
| **Two-event response (`12` test, `11` challenge)** | **`295`** | **`301`** | **`301`** | **`301`** |
| Challenge input / response | `677` / `143` | `811` / `270` | `962` / `300` | `963` / `305` |
| Stage 2 training total *(incl. EOS)* | `817` | `986` | `1,043` | `1,156` |

- **Output cap:** **Never use `256`** — all `23` two-event responses exceed `256` tokens. Both `inference/predict.py` and `evaluation/colab_eval.py` now default to **`max_new_tokens=320`** and explicitly report `stop_reason` (`eos` vs `length` vs `prompt_overflow`) with zero silent truncation.
- **Compact JSON (P3 candidate):** Compact serialization cuts median test output from **`144 → 113` tokens (~`22%`)** *only* if the model is trained to emit compact JSON directly; post-hoc compaction saves zero inference time.

### Measured Component Timings on Two Separate Windows Hosts (No LLM Inference!)
| Host | Specs | RAM Visible / Free | Pipeline Timed (`8,920` calls) | p50 | p95 | p99 |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **Audit Host A** *(v1)* | Win 11 Pro · `i5-1235U` (10C/12T) · Iris Xe · Py `3.13.13` | `15.69` / `~3.5 GiB` | Render + tokenize (`720` inputs) | `1.56 ms` | `2.57 ms` | `2.98 ms` |
| **Audit Host A** *(v1)* | Same | Same | Legacy v1 parse + validate + decide | `0.021 ms` | `0.045 ms` | `0.073 ms` |
| **Dev Host B** *(v2)* | Win 11 Home · `Ryzen 7 4800H` · `RTX 3050 4 GiB` (`3,962 MiB` free, drv `617.42`) · Py `3.14.3` | `15.42` / `5.36 GiB` | Legacy v1 replay (`audit_replay.py`) | `0.022 ms` | `0.029 ms` | `0.041 ms` |
| **Audit Host A** *(v2.1 recheck)* | Win 11 Pro · `i5-1235U` (10C/12T) · Iris Xe · Py `3.13.13` | `15.69` / `5.72 GiB` | Hardened v2.1 parse + validate + decide (`v2_1_recheck`) | `0.207 ms` | `0.474 ms` | `1.321 ms` |
| **Dev Host B** *(v2.2)* | Same | Same | **Hardened v2.2** (trusted envelope + full actor/owner/dep/tz/DST/overflow) | **`0.178 ms`** | **`0.281 ms`** | **`0.576 ms`** |

*Deterministic safety checking adds only ~`0.11–0.12 ms` at p95 — **<0.002%** of a 10-second CPU budget.*

---

## 09 / Capacity Planning & Cross-Document Alignment

Nominal raw weight arithmetic (`params × bits ÷ 8`, **excludes** quantization scales, unquantized tensors, KV cache, allocator, scratch buffers, and `Qwen3.5-4B` visual tower unless stripped):

| Artifact | Raw Weights | Est. Runtime Footprint | Host A (`3.5 GiB` free) | Host B (`5.36 GiB` free, `1.5 GiB` reserve) | Action |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `4B` at `FP32` | `14.90 GiB` | `~15.5+ GiB` | FAIL | FAIL (`17.0 > 5.36`) | Blocked by default in `predict.py` |
| `4B` at `FP16` | `7.45 GiB` | `~8.5+ GiB` | FAIL | FAIL (`10.0 > 5.36`) | Reference GPU/32 GB hosts only |
| `4B` at `Q4` | `1.86 GiB` | `~3.0+ GiB` *(est.)* | Borderline | Eligible for **trial** (`4.5 ≤ 5.36`) | Benchmark text-only GGUF CPU & partial GPU offload |
| `2B` / `0.8B` at `Q4` | `0.93` / `0.37 GiB` | `~1.8` / `~1.0 GiB` *(est.)* | Eligible *(new training)* | Eligible *(new training)* | **Cannot transfer 4B adapter**; must train & pass independently |

**Hypothetical Warm Service Time** (`687` prompt + `146` output tokens; **planning math, NOT measured**):
- `50 / 5` tok/s → `42.94 s` (`13.74 + 29.20`) · `100 / 10` tok/s → `21.47 s` (`2.8` cand/min serial!) · `200 / 20` tok/s → `10.74 s` · `200 / 30` tok/s → `8.30 s`.
- **Proposed pilot targets:** GPU reference `p50 ≤ 3 s / p95 ≤ 10 s`; CPU pilot `p50 ≤ 10 s / p95 ≤ 30 s`; `1.5 GiB` free-RAM reserve; any paging or call stutter forces fallback to manual review.

### Cross-Document Consistency Matrix (Zero Remaining Conflicts!)
| Setting | Blueprint v1.0 | Windows Design | Audit v1 | **Codebase v2 (Reworked)** |
| :--- | :---: | :---: | :---: | :---: |
| Default reminder lead time | `10 min` | `10 min` | Flagged `15m` mismatch | **`10 min` (`DEFAULT_LEAD_MINUTES=10`)** |
| Max generated tokens | `≤256` *(outdated!)* | `320` | Flagged `256` cuts 2-event | **`320` default** *(update Blueprint in next revision)* |
| `TIME_WINDOW` policy semantics | Unspecified | Due time, then subtract lead in UTC | Flagged missing offset | **Due time + tz offset, subtract lead in UTC** |
| Pilot mode confirmation | Assisted goal | Mandatory in pilot | Mandatory | **`policy_mode="pilot"` default in `predict.py`** |
| `trust_remote_code` | N/A | Minimized | Flagged `True` | **`False` default (opt-in flag)** |
| CPU silent `float32` load | N/A | Avoid | Flagged `14.9 GiB` trap | **Refused unless `--allow-cpu-fp32`** |

---

## 10 / P0 Closure Matrix & P1–P3 Execution Sequence

| Priority | Item | Status | Evidence / Next Step |
| :---: | :--- | :---: | :--- |
| **P0** | Fail-closed single-outcome policy engine (`scheduler.py`) | **CLOSED** | `audit_replay.py --policy hardened --assert-safe` + 24/24 tests |
| **P0** | Strict JSON parser (dup keys, `NaN`/`Inf`, size, depth, types, tz/DST) | **CLOSED** | `evaluation/validator.py` + adversarial unit tests |
| **P0** | Independent owner/op alignment, Wilson CIs, injection attribution | **CLOSED** | `evaluation/evaluate.py --strict-audit` |
| **P0** | Automated template/label defect & native-script auditor | **CLOSED** | `evaluation/data_audit.py` + `results/audit_v2_data_report.json` |
| **P0** | Tokenizer alignment, `trust_remote_code=False`, `max_new_tokens=320`, no silent truncation, no CPU `fp32` trap | **CLOSED** | `inference/predict.py`, `evaluation/colab_eval.py` |
| **P0** | Safe tar extraction + reconstructed Stage-2 script + manifest logging | **CLOSED** | `training/export_and_publish.py`, `run_kaggle_gpu.py`, `stage2_qlora_polish.py` |
| **P0** | Generator fix for `ನಾಳೆ`/`നാളെ` contradiction (v1 splits preserved) | **CLOSED** | `data/generate_dataset.py` L327/L364 |
| **P0** | Full Apache 2.0 `LICENSE`, filled adapter card, examples, `RELEASE_MANIFEST.json`, CI | **CLOSED** | `LICENSE`, `release/adapter_s2/README.md`, `examples/`, `.github/workflows/ci.yml` |
| **P1** | Independent fluent-speaker holdout + natural-prevalence stream | **OPEN** | Protocol ready in `docs/P1_HOLDOUT_AND_ANNOTATION_PROTOCOL.md` (`100+100/lang` dev, blinded test, double annotation) |
| **P2** | Pin upstream base revision, isolated PyTorch/PEFT load check, merge high-precision base, GGUF Q5/Q4 parity, AC/battery `llama-bench` | **OPEN** | Use `evaluation/benchmark_runtime.py --gguf <file>` & Windows Design §09 (`30` cold + `100+` warm) |
| **P2** | Train/evaluate `2B` or `0.8B` only if `4B Q4` misses latency/RAM gate | **OPEN** | Requires fresh training + `1 pp` noninferiority test vs frozen `4B` |
| **P3** | Compact JSON target (`-22%` output tokens), span-extraction `v1.1` contract, constrained decoding, verified prefix cache | **OPEN** | Test one variable at a time against frozen `v1.0` |

*Windows Build Order (per `PromiseLens_Windows_Engineering_Design.docx` §10):* **Phase 1** (policy & replay fixtures — **Python reference complete; ready to port to Rust!**) → **Phase 2** (offline manual Windows tray + SQLCipher/DPAPI + waitable timer + notifications) → **Phase 3** (`llama.cpp` worker spike via anonymous pipes + Job Object) → **Phase 4** (Outlook read-only delta + 2-account unread test) → **Phase 5** (Teams chat read-only + opted-in slice promotion).

---

## 11 / Exit Criteria, Training Provenance & Reproduction Commands

| Promotion Gate | Required Acceptance Test (Not Yet Met Unless Stated) |
| :--- | :--- |
| **Assisted pilot** | `0` auto-mutations; pass P0 suite (**MET in Python**), plus Windows sleep/restart/unread/privacy/packaging tests (**OPEN**). |
| **Automatic alarms** | On fresh natural-prevalence stream, **lower 95% CI bound ≥99% precision & ≥90% on-time recall** per language cohort; unsupported slices stay in review (**OPEN**). |
| **Rare harm** | `0` wrong-owner, false-closure, or unapproved-cancel events in **`≥2,995` independent relevant trials per claim** (`1 − 0.05^(1/2995) = 0.001`) (**OPEN**). |
| **Model switch** | Zero new critical errors, **1 pp noninferiority margin** on action precision & recall (paired thread-level CIs), verified speed/RAM gain (**OPEN**). |
| **Hardware capacity** | `≥30` cold launches + `≥100` warm cases across AC & battery, sustained 30-min burst, peak + `1.5 GiB` reserve (**OPEN**). |

### Training Provenance Reconciliation (Audit v1 §11 Resolved Honestly)
- **Stage 1 (`Adaption AutoScientist H100`, `571dd732-8f54-43c1-b01f-6d6a967e7c5a`):** `3,200` rows (`Original prompt → Original completion`), `r=64`, `alpha=128`, `4` epochs, `lr=1e-5`, `eval_loss: 0.03639 → 0.01096`. Archive: `adaption_qwen3_5_4b_promiselens_commitment_t_571dd732.tgz` (`317,157,620` B, Zstd tar).
- **Stage 2 (`Colab Free T4`, live session `Untitled0.ipynb`):** Audit v1 correctly observed that the **old local `training/stage2_qlora_polish.py`** lacked the 5-bucket padding and `logits_to_keep` optimizations described in README. Conversation run logs (`transcript.jsonl` steps `409–410`) confirm the **live Colab notebook genuinely ran** those patches (`micro_batch=1`, `grad_accum=16`, `dtype=float16`, grad checkpointing OFF, `5` buckets `[768..1280]`, `logits_to_keep`, `loss: 0.02491 → 0.00045`, `7533.9s`, peak `11,926 MB` VRAM), **but the `.ipynb` was not exported into the repo**. `training/stage2_qlora_polish.py` has now been updated as an explicitly labeled **faithful reconstructed port** with automatic `run_manifest.json` saving so future runs leave zero provenance gaps.

## 12 / Follow-Up Adversarial Review Closures (`PromiseLens_v2_followup.md`)

All four policy/clock/boundary blockers and all engineering/generator/manifest issues raised in `docs/PromiseLens_v2_followup.md` (against `61322f4` / `937e96b`) are now closed and verified in **`POLICY_VERSION="2.1.0-failclosed"`** (`34/34` tests OK):

| Follow-Up Finding | Closure Implemented & Verified |
| :--- | :--- |
| **1. Contextual speaker could authorize change** | `_action_bearing_message()` inspects only the latest cited turn (never union of earlier context speakers). Typed `ALLOWED_TRUSTED_EVIDENCE_TYPES` enforced per op. Missing `input_obj` fails closed (`missing_input_context`). Closures (`COMPLETE`), transfers (`DELEGATE`), and `CANCEL` require human approval even in `hardened` mode. `UPDATE` requires owner, verified `trusted_evidence`, or mutual recipient acceptance following an earlier owner proposal in evidence. Unaccepted interrogative/request `CREATE` turns are held (`possible_unaccepted_request`). |
| **2. Conditional `UPDATE` / `UNBLOCK` & duplicate `CREATE`s** | Single `_is_alarm_eligible()` gate shared across `CREATE`, `UPDATE`, and `MARK_UNBLOCKED` (conditional/tentative updates & unblocks return `WAIT_DEPENDENCY`/`HOLD_TENTATIVE` with `trigger_at=None` and `preserves_existing_alarm=True`). Content-based `idempotency_key` blocks duplicate `CREATE` entries in one response while keeping distinct tasks (`invoice` vs `slides`) independent. |
| **3. Pilot holds carried conflicting fields** | `HOLD_ACTIONS` sanitizer forces `trigger_at=None`, `trigger_utc=None`, `closes_commitment=False`, `blocks_state_mutation=True`, and moves proposed values into separated `preview`. Default `schedule_events(..., policy_mode="pilot")`. `assert_decision_invariants()` enforced across all `892` rows in CI & tests. Added `revalidate_confirmation()`. |
| **4. Live clock, DST spring-forward, bidirectional check, overflow** | `predict.py` defaults to live `datetime.now(timezone.utc)` (`--reference-time` strictly for replay). Trigger UTC converts back through **named `ZoneInfo(tz_name)`** (`2026-03-08 03:05 EDT - 10m -> 01:55 EST`, not nonexistent `02:55 EDT`). Bidirectional contradiction detector catches `"today"` → tomorrow. `validate_input()` + `OverflowError`/`ValueError` guards safely hold offset-less and year-0001 timestamps. |
| **5. Native script dropped & frozen v1 unprotected** | Fixed `data/generate_dataset.py` L327 & L364 to keep **native Kannada & Malayalam script** (`"{due} {obj} ಕಳಿಸ್ತೀನಿ."` / `"{due} {obj} അയക്കാം."`). Temp-dir verification confirmed **`tom_defects=0`** across all 5 splits and restored native counts (`train: kn+ml=71`, `train_v2: 59`, `dev: 8`, `test: 10`, `challenge: 4`). Both generators now default to `data/v1_1` / `benchmark/v1_1` and refuse to overwrite frozen v1 without `--overwrite-v1`. `data_audit.py` tracks per-language native-script counts (`languages_with_zero_native_script`). |
| **6. Evaluator contract mismatch** | `evaluate.py` preserves `stop_reason` (`"unknown"` on legacy v1 rows; `"length"` / `"prompt_overflow"` fail strict audit), supports `--strict-timezone`, adds `task_lead_verb_conflict_count` (catching `test_00352` `confirm->send`), and shares `DEFAULT_MAX_PROMPT_TOKENS=1500` / `DEFAULT_MAX_NEW_TOKENS=320` with `predict.py` and `colab_eval.py`. |
| **7. Windows CRLF manifest failure & stale raw bundles** | Added `.gitattributes` enforcing LF for text/code/JSONL and binary for `.safetensors`/`.docx`/`.zip`/`.tgz`. Upgraded `RELEASE_MANIFEST.json` to v2 (`36` `source_files` + `6` `binary_files`, `sha256` + diagnostic `sha256_lf`). CI now always runs `--verify-source`. Added `--verify-bundle` (correctly flags `promiselens-releases/kaggle` at `937e96b` as holding pre-hardening `ede82a6` scripts until rebuilt). |
| **8. Report count typo (`192` → `193` in v2.0)** | Corrected above; in v2.1 (`11` date-only `MARK_UNBLOCKED` moved to `HOLD_UNSCHEDULED`), pilot `HOLD_FOR_CONFIRMATION` is **`182` (`test`) / `34` (`challenge`) / `3` (`ood`)**. |

---

## 13 / Independent v2.1 Recheck Closures (`PromiseLens_v2_1_recheck.md`)

All findings from `docs/PromiseLens_v2_1_recheck.md` (against `02121fc`) are now addressed in **`POLICY_VERSION="2.2.0-failclosed"`** and **`RELEASE_MANIFEST.json` v2.1** (`38/38` unit tests OK, `0` CRLF source files):

| Recheck Finding | Closure Implemented & Verified |
| :--- | :--- |
| **1. Late approval at 2:55 PM for 2:50 PM trigger (`3 PM` due)** | `revalidate_confirmation()` checks `trigger_utc <= ref_utc` and returns **`(False, 'trigger_passed_remind_now_or_reschedule')`**. Missing preview deadlines are rejected (`missing_preview_deadline`). |
| **2. Null `target_revision`, missing revision check, schema conflict** | Removed extra `revision` assumption from `validate_input()` (strict v1 schema preserved). Added optional **trusted `local_context` envelope** outside v1 input (`account_id`, `source_id`, `source_revision`, `target_revisions`, `decision_id`, `trusted_evidence_verified`). Existing-target confirmations **reject** missing/null/mismatched/deleted revisions (`missing_target_revision_envelope`, `stale_target_revision`, `target_deleted_or_missing_revision`) and enforce single-use `consumed_decision_ids`. Added reference `prepare_atomic_commit()`. *(Live SQLCipher/Rust transaction caller remains an open Windows Phase 2 item.)* |
| **3. Six synthetic actor/owner/dependency/evidence probes** | All 6 tested in **both `hardened` and `pilot` modes**: (1) owner statement + recipient question `"Could we move it to 5 PM?"` held; (2) outsider `MARK_CLAIMED_COMPLETE` / `MARK_BLOCKED` held; (3) ownership drift (`existing=u2, event=u1`) held; (4) `UPDATE` silently dropping existing `CONDITIONAL` dependency returns `WAIT_DEPENDENCY`; (5) `input_obj.trusted_evidence` `"pending"` without `local_context.trusted_evidence_verified` `verified is True` held; (6) `u2`-only `"I need this before 3 PM."` and `CREATE` with `input_obj=None` both held. Executable hardened `UPDATE` sets `preserves_existing_alarm=False, replaces_existing_alarm=True`. |
| **4. Time checks on `UPDATE`, late acks, nested `recipient_ids=[{}]`, scoped dedupe** | `_detect_temporal_word_conflict()` runs on ALL `ALARM_PRODUCING_OPS` (`CREATE`, `UPDATE`, `MARK_UNBLOCKED`). Late delivery acks (`CONFIRM_COMPLETE`, `MARK_CLAIMED_COMPLETE`, `CANCEL`, `MARK_BLOCKED`, delegation) skip `stale_deadline_expired`. `validate_input()` validates nested `existing_commitments` fields and runs in `predict.py` **before loading model weights**. Scoped `idempotency_key` includes `account_id`, `source_id`, `source_revision`, and `sorted(recipient_ids)`, plus cross-request `seen_idempotency_keys`. |
| **5. Versioned training paths & manifest CRLF/omission bugs** | `generate_train_v2.py` adds `--bench-dir`; `run_kaggle_gpu.py` defaults to `--dataset-version v1_1` (`data/v1_1`, `benchmark/v1_1`), adds `--base-revision`, and writes `pipeline_run_manifest.json`. Normalized all 5 CRLF files (`LICENSE`, `dev/test/challenge.jsonl`, `audit_replay.py`) to LF (`0` CRLF remaining). `verify_release.py` now **rejects omitted source/binary files** independently of manifest JSON keys (`build_manifest` fails without `--allow-partial-source-only`). |
| **6. Strict reports & `--require-eos` gate** | Refreshed all 3 strict reports (`test`, `challenge`, `ood`) with `--strict-timezone` (`stop_reason={'unknown': n}`, `verb_conflicts`: `test=5`, `challenge=2`, `ood=0`). Added `--require-eos` release gate to `evaluate.py` and `audit_replay.py` (cleanly exited `2` on historical unknown-stop rows). |

**Still Honestly Open:** Live transactional commit caller (Windows Phase 2 Rust/SQLCipher app), remaining v1.1 synthetic gaps (`14` past EOD, `edited`, same-owner multi, `night`/`afternoon`/`after_lunch` windows, `ta-en`/`te-en` native script), P1 fluent-speaker holdout, P2 pinned PyTorch/PEFT + GGUF/`llama.cpp` + AC/battery laptop benchmarks, and rebuilding `PromiseLens_TotalRawData` (`937e96b`) from current source.

---

### Exact Local Reproduction Commands

```bash
# 1. Full P0 regression, adversarial follow-up & invariant suite (38 tests, pure stdlib)
python -m unittest discover -s tests -v

# 2. Legacy v1 vs Hardened v2.2 vs Pilot replay gate (asserts invariants & 0 unsafe actions)
python evaluation/audit_replay.py --policy both --assert-safe

# 3. Reproduce v1 scores + strict v2 audit diagnostics (independent owner, Wilson CIs, injection, stop_reason, verb conflicts)
python evaluation/evaluate.py --gold benchmark/test.jsonl --pred results/final_test/s2_test.jsonl --compare-baseline results/final_test/base_test.jsonl --strict-audit --strict-timezone
python evaluation/evaluate.py --gold benchmark/challenge.jsonl --pred results/final_test/s2_challenge.jsonl --compare-baseline results/final_test/base_challenge.jsonl --strict-audit --strict-timezone
python evaluation/evaluate.py --gold benchmark/realworld_ood_probe.jsonl --pred results/final_test/s2_ood.jsonl --compare-baseline results/final_test/base_ood.jsonl --strict-audit --strict-timezone

# 4. Deep dataset & benchmark defect audit (incl. per-language native-script regression checks)
python evaluation/data_audit.py --out results/audit_v2_data_report.json

# 5. Manifest v2 verification (source subset on every checkout; full binary check for release; bundle staleness check)
python evaluation/verify_release.py --verify-source RELEASE_MANIFEST.json
python evaluation/verify_release.py --verify RELEASE_MANIFEST.json
python evaluation/verify_release.py --verify-bundle path/to/release_bundle

# 6. Component timing + memory fit gate (add --gguf path/to/model.gguf once converted)
python evaluation/benchmark_runtime.py --out results/audit_v2_runtime_ryzen7_rtx3050.json

# 7. Edge-case replay walkthrough
python demo/replay_demo.py --gold benchmark/challenge.jsonl --pred results/final_test/s2_challenge.jsonl --ids challenge_00002 --policy-mode hardened
python demo/replay_demo.py --gold benchmark/test.jsonl --pred results/final_test/s2_test.jsonl --ids test_00149 test_00559 test_00355 test_00022 test_00065 --policy-mode hardened
```
