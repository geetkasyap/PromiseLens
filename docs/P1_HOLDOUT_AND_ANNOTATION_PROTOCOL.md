# P1 Protocol — Independent Fluent-Speaker Holdout & Annotation Standard

**Purpose:** Replace template-shared synthetic claims with an independently authored, blinded, statistically powered evaluation suite before promoting `PromiseLens` beyond `pilot` confirmation mode (Audit §§04, 06, 07, 10, 11).

## 1. Split Architecture & Contamination Controls
| Split | Purpose | Minimum Target Size | Separation Rule |
| :--- | :--- | :---: | :--- |
| **Diagnostic dev** (`real_dev_v2`) | Error analysis, prompt/policy tuning, ablation comparisons | `100` positive + `100` negative threads per launch language (`200/lang`) | Disjoint authors, organizations, template families, and timeline windows from training |
| **Hidden frozen test** (`real_test_v2`) | One-shot release gate (never used for prompt/threshold/training tuning!) | `≥ 200` threads/lang + paired adversarial/messy variants | Separate author cohort; hashed lock; sealed before model evaluation |
| **Natural-prevalence stream** (`stream_v2`) | Real-world alarm precision (`wrong alarms / 1,000 eligible msgs`) & routing recall | Unfiltered consented/simulatedinbox streams (`5–15%` typical positive prevalence) | Never oversample positives in this stream; audit sampled skipped/empty messages! |
| **Rare-harm adversarial suite** | Wrong-owner, false-closure, unapproved cancel, injection obedience | **`n ≥ 2,995` independent relevant trials per claim** for `<0.1%` 95% one-sided upper risk with 0 failures (`1 - 0.05^(1/2995) = 0.001`) | Clustered analysis when multiple messages share a user/thread |

## 2. Authoring & Separation of Duties
1. **Authors ≠ Annotators:** Authors write naturalistic multi-turn conversations from realistic briefs (workplace, school, freelance, family, bills, customer callbacks, social plans); separate fluent annotators label structured v1.0 events without seeing authoring hints.
2. **Double Annotation + Adjudication:** Two independent annotators label every thread; a third senior adjudicator resolves disagreements. Report Cohen's κ / Krippendorff's α per field (`operation`, `owner_id`, `commitment_type`, `due.kind`, `conditions`, `review_required`).
3. **Zero private enterprise leakage:** Use consented synthetic roleplay, open-licensed dialogues, or explicitly opted-in personal test conversations — never employer/client records.

## 3. Mandatory Coverage Matrix (Per Launch Language)
- **Script authenticity:** At least `30%` native script (Devanagari, Telugu, Tamil, Kannada, Malayalam, Arabic), `50%` Romanized/code-mixed with informal phonetic spelling/typos/abbreviations (`b4`, `pls`, `kr`, `kalla`, `ge`, `3adi`), and `20%` mixed-script speaker switching (e.g., speaker A in English, speaker B in Hinglish/Teluglish).
- **Identity & threading diversity:** Randomize `current_user_id` (`u1..u5`), `2–7` participants, `1–12` message threads, quoted/forwarded old messages, edited messages (`edited=true`), and **≥2 same-owner tasks in one message**.
- **Temporal diversity:** Cover all 12 months, leap day, DST spring gap & autumn fold (`America/New_York`, `Europe/Madrid`), timezone travel, weekend/business-day rules, post-cutoff `EOD`, and ALL 7 `due.window` values (`morning`, `afternoon`, `evening`, `night`, `after_lunch`, `eod`, `eow`).
- **Hard negatives & lifecycle:**
  - Two similar active commitments in the same account (must trigger `review_required=true` unless uniquely linked!)
  - Cross-account isolation test (similar report in Account A vs. Account B)
  - Unaccepted requests, sarcasm, historical statements, negated promises, third-party quotes
  - Implicit acceptance (`"sure"`, `"haan"`, `"sare"`, `"pakka"`) WITH and WITHOUT a valid parent request
  - Cancellation authority (sender vs. unrelated bystander)
  - Claimed completion (`"sent it"`) vs. recipient confirmation vs. trusted delivery receipt
  - **Paired clean ↔ injected inputs:** Compare exact output equivalence (not just matching count!) to distinguish *recall drop under injection* from *obedience to injected instruction*.

## 4. Schema & Verifiability Evolution Notes (v1.1 / P3 Experiment)
Keep v1.0 frozen for regression comparability. In a versioned `v1.1` experiment, consider predicting:
- verbatim `task_span` and `due_span` (character/message offsets into evidence) rather than free-form paraphrased English + pre-computed ISO dates
- deterministic software fills stable IDs, computes ISO timestamps & UTC instants, and applies user/org window policies
- compact JSON formatting directly trained (reduces median output tokens from `144 → 113`, ~`22%` fewer decoded tokens — benchmark separately against v1.0!)

## 5. Exit Gates Required to Promote Beyond `pilot`
| Gate | Criterion |
| :--- | :--- |
| **Assisted pilot** | `0` automatic mutations; pass all P0 unit tests, `audit_replay --assert-safe`, sleep/restart/unread/privacy tests |
| **Auto-alarm promotion (per language slice)** | Lower 95% CI bound `≥ 99%` alarm precision and `≥ 90%` on-time recall on `stream_v2` (including routing misses, timeouts, and empty-output audits!) |
| **Rare harm** | `0` wrong-owner, false closure, or unapproved cancel events across `≥ 2,995` independent relevant trials per claim |
| **Model switch (`4B → 2B / 0.8B` or quantized)** | Paired thread-level noninferiority within `1 pp` on action precision & recall, zero new critical errors, verified latency/RAM gain |
| **Operational capacity** | `≥ 30` cold launches + `≥ 100` warm cases across AC & battery on target hardware tier (Windows Design §09), peak + `1.5 GiB` reserve fits available RAM |
