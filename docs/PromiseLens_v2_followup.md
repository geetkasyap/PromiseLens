# PromiseLens v2 follow-up review

**Decision — continue with an offline, confirmation-only prototype. Keep automatic scheduling and lifecycle changes off.** The application rules improved substantially. There is no new measured model accuracy or generation speed in the supplied artifacts.

Reviewed main commit `61322f4` against `ede82a6` and the local Hugging Face and Kaggle copies in `PromiseLens_TotalRawData` at `937e96b`. This review covers source, fixtures and stored predictions. It does not certify a remote release or Windows notification delivery.

## What changed

| Measure | Original | Rechecked v2 |
|---|---:|---:|
| Test event match | 541/574 | 541/574 (94.25%) |
| Challenge event match | 124/131 | 124/131 (94.66%) |
| Hand-authored event match | 4/9 | 4/9 (44.44%) |
| Test and challenge conditional CREATE alarms | 18 + 3 | 0 + 0 in hardened replay |
| Stale test schedules against the source clock | 1 | 0 |
| Test review flags paired with mutation action names | 24 | 0 |
| Test UPDATE decisions with no trigger | 14 | 0 |
| Test SCHEDULE decisions | 115 | 92 hardened, 0 pilot |

All 24 tests passed. Both models’ saved overall scores reproduced on all three final splits. The Stage 2 strict diagnostics and the dataset audit matched their checked-in reports. The 892-row pilot replay emitted **193 test, 38 challenge and 3 hand-authored confirmation holds**. The v2 document reports 192 test holds. The observed 193 comprise 92 schedule, 24 delegate, 21 claim, 20 complete, 18 cancel, 11 unblock and 7 update proposals.

Of 98 test labels eligible under the original narrow alarm rule, 92 were scheduled, 90 agreed on the timestamp, and 84 matched every event field. Literal field differences include legitimate paraphrases. Two date disagreements involve disputed Kannada labels. Five cases were held and one was missed. These counts measure a safety/coverage tradeoff on synthetic fixtures. They are insufficient to estimate the precision of alerts in an inbox.

**Identity check.** Both raw adapter files and the new manifest give SHA-256 `a1b9be1623dc88ae810777553333649ceb26ec523768b1eda94cd07e6a82da98`, the original adapter. Prompts, frozen benchmark and final predictions have no Git changes. Both training JSONL files match the raw bundles after newline normalization. The 3,200 and 2,000 prompt/completion pairs correspond to those original rows. The revised training program is a recipe for a future run.

## Remaining release blockers

The probes below supplied synthetic input and model-shaped output directly to the policy. They demonstrate what it accepts if extraction goes wrong. They do not estimate how often the model makes those mistakes. No notification or real account action was performed.

### 1. A contextual speaker can accidentally authorize a change

[Authority check](../inference/scheduler.py#L400) and [decision branches](../inference/scheduler.py#L590). I cited an earlier request from the recipient alongside the owner’s later “I just sent it.” Hardened mode accepted CONFIRM_COMPLETE and returned COMPLETE. An outsider’s cancellation alone was held, but adding that earlier request to the evidence changed the decision to CANCEL. A third-party UPDATE was also accepted. Calling the scheduler without input context can return CANCEL without checking a target at all.

Require a specific action-bearing message, verified actor and current target revision. Context IDs cannot authorize a change. Check the kind and provenance of trusted evidence, not just a matching commitment ID. Hold missing context. Require human approval for closures and transfers. A valid participant ID alone also let a request with no acceptance generate an own-task SCHEDULE in a simulated bad extraction.

### 2. A conditional update can still return an alarm time

[UPDATE logic](../inference/scheduler.py#L677). For an existing pending item, a valid UPDATE with type and state CONDITIONAL, an unresolved legal approval and a 5 PM deadline returned UPDATE with a 4:50 PM trigger. The CREATE safeguards do not cover this path. The current replay checks conditional SCHEDULE and triggerless UPDATE, so this combination escapes it.

Apply one eligibility rule to every alarm-bearing operation, including UPDATE and UNBLOCK. Hold the proposed change, preserve the accepted alarm until resolution, and never expose a new executable trigger while conditions remain. Two identical CREATE entries in a single response also returned two schedules. Reject duplicates and persist an idempotency key that still permits genuinely distinct tasks.

### 3. Pilot decisions still carry conflicting fields

[Pilot conversion](../inference/scheduler.py#L722). No pilot action name authorized an immediate mutation. Across all 892 predictions, 118 confirmation holds still carried a trigger, 25 had `closes_commitment=true`, and 55 tentative holds had both `review_required=true` and `blocks_state_mutation=false`. A client following the action name stays safe. A client acting on the other fields could disagree.

Put proposed values in a separate preview. For every hold, block mutation, clear execution fields, and set closure false. Default the reusable scheduler to pilot as the CLI already does. Check these invariants for every held decision in CI, including tentative and waiting branches. Confirming must revalidate the target and time.

### 4. The clock and input boundary need work

- [Live caller](../inference/predict.py#L173) and [reference time](../inference/scheduler.py#L533). The CLI omits the commit clock. The shipped 10:01 AM example returned a 2:50 PM schedule even when replayed long after the 3 PM deadline. Supplying a same-day 4 PM reference correctly produced a hold. Use the later of source and current UTC at approval and dispatch. Inject a historical clock only for replay.
- [Local time conversion](../inference/scheduler.py#L264). New York on 8 March 2026, 03:05 EDT minus 10 minutes, produced 06:55 UTC correctly but displayed a nonexistent 02:55 at −04:00. Convert the UTC trigger back through the named zone to obtain 01:55 at −05:00. Also check contradictions in both directions. A “today” message mapped to tomorrow passed.
- [Input timestamp handling](../inference/scheduler.py#L355). Removing the UTC offset from the second sample message passed the input schema, then raised TypeError when comparing the parsed times. An exact year-0001 date with a positive offset raised OverflowError. Validate all input IDs, timestamps and offsets before evaluating evidence. Hold out-of-range dates and malformed inputs without throwing.

## What to fix before another training run

1. **Restore language coverage while fixing template dates.** I ran the new generator in memory with its original seeds and generated Stage 2 in a temporary directory. The same-day/tomorrow detector went from 41 flags to zero across train, Stage 2, dev, test and challenge. However, the two replacements in [generate_dataset.py](../data/generate_dataset.py#L327) use Romanized text. Rows with Kannada or Malayalam script combined dropped from **71 to 0** in Stage 1, **59 to 0** in Stage 2 and **10 to 0** in test. Keep both native and Romanized templates. Insert the date only from the selected due expression. Test minimum script counts per language.
2. **Protect frozen evaluations.** [The generator](../data/generate_dataset.py#L1030) writes into the existing benchmark paths. With these seeds it would change 8 dev, 10 test and 4 challenge inputs. Use a new version directory and assert immutable v1 hashes. The original training rows still have 14 past exact CREATE deadlines, no edits, a fixed current user and no same-owner multi-event rows. Include long replies, owner permutations, missing antecedents and conflicting edits in a separate blinded set.
3. **Score the same contract the app uses.** [The evaluator](../evaluation/evaluate.py#L365) drops stop reasons. In a one-row check, a correct JSON body marked `stop_reason=length` scored 1.0 while the CLI holds any non-EOS result. Track incomplete outputs as failures. Mark historical rows with no stop metadata as unknown. Align prompt role, input limits (2,048 batch vs 1,500 CLI) and strict timezone checks. Keep relaxed historical scoring alongside stricter action metrics. In test_00352, “send” and “confirm” pass the task overlap threshold despite conflicting wording in the conversation.
4. **Demonstrate a model gain.** Run the old and candidate adapters on the same pinned base and blinded conversations. Compare on-time alarm precision and recall, task meaning, disputed dates, wrong-person changes, false closure and review burden by language. Keep the 12 hand-authored rows as regressions. They still show a missed Hindi commitment, Telugu time and condition drift, and a Tamil tentative promise converted into an invented condition. A held or empty response cannot correct the underlying extraction.

## Release and laptop checks

The manifest command failed on this Windows checkout. **5 of 42 files matched directly, 31 matched after CRLF-to-LF normalization and 6 paths under release/adapter_s2 were absent.** The adapter hashes were verified separately. The local raw bundles’ scheduler, predictor and validator match the original source at ede82a6. Running the copies would use the old behavior. Build each package from current source, verify actual package paths and bytes, and test the packaged entry point. CI currently skips the manifest when weights are absent. Verify the source subset on every checkout and require the complete package check for release.

On the i5-1235U, Windows 11 Pro, Python 3.13.13, 15.69 GiB visible and 6.03 GiB available, the supplied benchmark timed 8,920 warm parse, validation and decision calls. Median **0.157 ms**, p95 **0.378 ms**, p99 **0.644 ms**. These numbers exclude generation. The 4B Q4 estimate including reserve is 4.5 GiB, enough to justify a trial at that snapshot. No matching base or GGUF was available. Full latency, peak memory, sustained throughput and battery impact remain unknown. The supplied Ryzen/RTX report also marks GGUF as unrun.

**Next decision.** Fix policy and package consistency first. Then compare the pinned reference and Q5/Q4 exports with the same prompts and approval rules. On the i5, test 30 cold starts and 100+ warm inputs on AC and battery with office apps open, including a burst of 10. Measure time to a validated suggestion, queue delay, peak memory and failed cases. Use the Windows design’s proposed 10 s median and 30 s p95 warm CPU goals. Consider training a smaller model after that measurement.

## Reproduction

Run from the project root. The final command exposes the checkout and packaging differences above.

```powershell
python -m unittest discover -s tests -v
python evaluation/audit_replay.py --policy both --assert-safe
python evaluation/data_audit.py
python evaluation/benchmark_runtime.py
python evaluation/verify_release.py --verify RELEASE_MANIFEST.json
```
