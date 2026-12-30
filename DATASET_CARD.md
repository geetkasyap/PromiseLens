# Dataset Card — PromiseLens v1.0 & PromiseBench-MX

## Summary
**PromiseLens** is a synthetic, state-first multilingual and code-mixed commitment-state reasoning dataset and independent benchmark (**PromiseBench-MX**). Every scenario constructs the ground-truth structured commitment state first (participant IDs, timestamps, timezones, operations, lifecycle transitions, temporal constraints, conditions, and review flags) and deterministically renders conversational realizations across **9 language groups** and **8 script systems**.

## Splits & Audited Stats (v1 Frozen — Never Modified)
Validated with both `evaluation/validator.py` (Draft 2020-12 JSON Schema: **0 schema errors across all 6,602 rows**) and `evaluation/data_audit.py` (template/label defect diagnostics):

| Split | Rows | Within-Split Dupes | Template-Masked Overlap w/ Train¹ | Native Script Rows² | `ನಾಳೆ`/`നാളെ` Same-Day Defects | Past-Exact `CREATE` | Missing Ops |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` (`data/train.jsonl`) | 3,200 | 45 | — | `289` (`9.0%`) | `15` | `11` | None |
| `train_v2` (`data/train_v2_2000.jsonl`) | 2,000 | 0 | — | `172` (`8.6%`) | `17` | `3` | None |
| `pilot_150` (`data/pilot_150.jsonl`) | 150 | 0 | *(150/150 subset of train)* | `13` (`8.7%`) | — | `1` | — |
| `dev` (`benchmark/dev.jsonl`) | 360 | 0 | `109 / 360` *(audit)* | `35` (`9.7%`) | `2` | `0` | None |
| `test` (`benchmark/test.jsonl`, **FROZEN**) | 720 | 0 | `226 / 720` *(audit)* | `54` (`7.5%`) | `5` | `1` (`test_00559`) | None |
| `challenge` (`benchmark/challenge.jsonl`) | 160 | 0 | `58 / 160` *(audit)* | `11` (`6.9%`) | `2` | `0` | **`MARK_BLOCKED`** |
| `realworld_ood_probe` (hand-authored) | 12 | 0 | `0 / 12` | `0` (`0.0%`) | `0` | `0` | 6 ops absent |

¹ Shared normalized speaker + text fingerprint after masking known training task objects with `#` (measured in `PromiseLens_Model_Readiness_Audit.docx`). Exact unmasked cross-split overlap between train and `dev`/`test`/`challenge` is **0**. Note `train` and `train_v2` share `41` fingerprints.  
² Rows containing at least one Arabic (`U+0600–06FF`) or Indic (`U+0900–0D7F`) Unicode character in message text.

## Known v1 Synthetic Defects & Shortcuts (Audited Transparently)
1. **Hardcoded native-script "tomorrow" templates (fixed in `generate_dataset.py` for future v1.1+, v1 splits left frozen):** Two templates (`"ನಾಳೆ {obj} ಕಳಿಸ್ತೀನಿ ({due})."` and `"നാളെ {obj} അയക്കാം ({due})."`) prefixed "tomorrow" ahead of arbitrary `{due}` slots (including same-day clock times, `EOD`, and Malayalam `innu vaikit` = "this evening"), causing `41` true single-event contradictions across v1 splits (`train: 15`, `train_v2: 17`, `dev: 2`, `test: 5`, `challenge: 2` — notably `test_00343`, `test_00442`, `test_00463`, `test_00488a`, `test_00555`, `challenge_00040`, `challenge_00139`, `dev_00040a`, `dev_00095a`).
2. **Post-cutoff `EOD` labels:** `11` `train`, `3` `train_v2`, `1` `pilot_150`, and `1` `test` (`test_00559`) `CREATE` rows resolve `EOD=18:00` after a `22:00–23:30` message timestamp.
3. **Structural homogeneity:** All `5,200` training and `720` test rows use `current_user_id="u1"` and exactly `3` participants; `546/720` test rows have `1` message; `0` rows have `edited=true` or same-owner multi-event extraction; base dates span only `8` days in December 2026; `due.window` omits `night`, `afternoon`, and `after_lunch` across all synthetic splits.
4. **Missing antecedents & verb bias:** `test_00607b` expects `"lease renewal draft"` / `"finance approval"` from `"te lo mando mañana if me aprueban"` with no antecedent message. Many non-English templates normalize verbs to `"Send ..."`.
5. **No real-world prevalence:** Synthetic `~78%` positive rate vastly exceeds real inboxes; always evaluate real-world alarm precision on a separate natural-prevalence stream (see `docs/P1_HOLDOUT_AND_ANNOTATION_PROTOCOL.md`).

## Privacy & License
- **100% synthetic** (except 12 hand-authored `realworld_ood_probe` messages). Zero private emails, Teams chats, employer records, or PII.
- Apache 2.0 (see full text in `LICENSE`).
