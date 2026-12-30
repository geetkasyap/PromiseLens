# PromiseLens 2.1 independent recheck

**Decision — proceed with a local preview prototype. Fix confirmation before connecting it to saved reminders. Keep automatic actions off.** The previous regression cases mostly pass. The claim that all follow-up issues are closed is premature.

Reviewed `02121fc` against `61322f4` and the local release copies at `937e96b`. I used the supplied predictions and additional synthetic input/output pairs. The latter test what the application accepts when extraction is wrong. They do not show how frequently a model produces those errors. No live inference, external publishing or notifications took place.

## Results I reproduced

| Check | Result |
|---|---|
| Unit tests and replay | 34/34 passed. All 892 stored Stage 2 predictions replayed, with matching saved overall scores for Stage 2 and baseline. |
| Pilot | 182 test, 34 challenge and 3 hand-authored confirmation holds. No direct execution action. No holds with executable trigger, closure flag or permission to mutate. |
| Hardened test replay | 92 schedules from 98 eligible labels, 90 agreeing on the deadline. Zero conditional schedules, stale schedules against source time, or updates without triggers. |
| Prior failure cases | Old context no longer authorized the tested outsider cancellation or self-confirmation. The conditional update waited. The second identical CREATE was held. The offset-less message and extreme date were held. The spring transition produced 01:55 EST for a 03:05 EDT deadline with 10 minutes’ lead. |
| Model | Same adapter SHA-256 in both local bundles and manifest, beginning `a1b9be1623dc`. Same frozen predictions. Test 541/574, challenge 124/131 and hand-authored 4/9 event matches. No evidence of improved learned accuracy. |
| Laptop | Windows 11 Pro, i5-1235U, Python 3.13.13, 15.69 GiB visible, 5.72 GiB available at inspection. For 8,920 warm parse, validation and policy calls, p50 0.207 ms, p95 0.474 ms, p99 1.321 ms. No GGUF or matching cached base available. Generation, peak inference memory, cold load and battery impact remain unmeasured. |

## Fix before saving any approved change

### 1. Recheck the alarm and the commitment at approval

[Confirmation check](../inference/scheduler.py#L211) · [revision lookup](../inference/scheduler.py#L845) · [input schema](../schema/promiselens_v1.0.input.schema.json#L67)

- A 3 PM deadline with a 2:50 PM alarm returned `ok_to_commit` at 2:55 PM. The check considers the deadline only. Return an explicit “Remind now or choose another time” decision if the trigger has passed. Never submit an old trigger.
- Of 219 pilot confirmation holds, **109 targeted existing commitments** (90 test, 17 challenge, 2 hand-authored). All 109 had a null target revision. A separate update with no expected revision passed even when I supplied current revision 88. With expected revision 3, the same check correctly rejected 88. The v1 schema forbids the extra revision field used in tests. A missing preview deadline also skips the comparison.
- Carry source and target revisions in a trusted local envelope outside the v1 model input. Require them for existing targets. Inside one write transaction, reload current state, reject missing, changed or deleted items, recheck evidence and authority, and compute a fresh trigger. Make confirmation single use. The helper has no live commit caller in the supplied code.

### 2. Bind actions to the correct speaker and target

[Actor checks](../inference/scheduler.py#L588) · [trust check](../inference/scheduler.py#L446) · [eligibility](../inference/scheduler.py#L641)

The following were **hardened policy results**, not executed changes. Pilot interposes confirmation for these actions.

| Synthetic probe | Observed | Required behavior |
|---|---|---|
| Owner says “The original time is 3 PM.” Recipient asks “Could we move it to 5 PM?” Model proposes UPDATE citing both. | UPDATE at 4:50 PM | Keep 3 PM. Require a linked proposal and acceptance. Any earlier owner turn currently qualifies. |
| Third party claims completion or says they are blocked | MARK_CLAIMED or BLOCK | Verify the actor for these operations too. Preserve the existing schedule on uncertainty. |
| Existing owner u2, event owner u1, speaker u2 | UPDATE with a trigger for u1 | Reject ownership drift outside an approved transfer. |
| Existing item conditional on legal approval, proposed UPDATE silently drops the condition | Timed UPDATE | Preserve unresolved dependencies independently of model output. |
| Outsider UPDATE with typed evidence marked “pending” and no verification flag | UPDATE | Accept only independently verified, target-specific evidence. Missing verification currently defaults to true. The schema rejects an explicit verified field. |
| Only u2 speaks, ending with “I need this before 3 PM.” Model assigns a firm CREATE to u1. | SCHEDULE | Require owner acceptance. The question-pattern filter alone is insufficient. A CREATE with no input context also scheduled. |

Add a test for each row in both modes. Require a review hold for unsupported evidence before creating any approval preview. Recheck the scheduled target against stored owner, condition, state and revision. Make the intended replacement explicit. A successful hardened UPDATE currently carries both a new trigger and `preserves_existing_alarm=true`.

### 3. Handle time, malformed input and duplicate identity consistently

- [Time conflict detection](../inference/scheduler.py#L512) covers CREATE only. An UPDATE saying “tomorrow at 5 PM” with a same-day timestamp scheduled today. Apply time checks to all alarm-producing operations. Conversely, a valid recipient acknowledgement after an old deadline became a stale-deadline review hold. The same receipt with an unspecified due reached confirmation. Alarm expiry should not prevent acknowledging a late delivery.
- [Input validation](../evaluation/validator.py#L216) accepted an existing commitment with `recipient_ids=[{}]`. The authority check then raised TypeError. Validate nested owner, recipient, state and dependency fields before policy processing and reject malformed input before loading the model.
- [Duplicate detection](../inference/scheduler.py#L171) held the second of two separate deliveries to different recipients because the key omits recipients. Include scoped source identity, revision, recipients and distinguishing task evidence. Test replay across requests as well as within an answer.

## Fix before training or shipping

**The revised generator works, but the default training path still uses v1.** I ran both generators in a temporary clean clone. Native Kannada/Malayalam rows returned to 71 in training, 59 in Stage 2, 8 in dev, 10 in test and 4 in challenge. The tomorrow/same-day detector fell from 41 flags to zero. Both training splits together still have 14 past exact CREATE labels, no edited examples, no same-owner multi-event examples, and no night, afternoon or after-lunch windows. Test still has 226/720 masked template matches with training. The outputs passed JSON Schema checks.

[Kaggle runner](../training/run_kaggle_gpu.py#L85) reads unversioned training and benchmark files. [Stage 2 generation](../data/generate_train_v2.py#L48) checks overlap against the old benchmark. Pass explicit versioned paths through generation, audit, training and evaluation. Retain v1 as a separate historical comparison. Require a manifest of the actual training file, base revision and adapter. Before claiming a gain, compare fresh predictions on a blinded set of natural conversations.

**Release verification is still failing.** The existing checkout had 25 line-ending mismatches. A fresh local clone had five, all identical after normalization. The manifest expects non-LF bytes for LICENSE, benchmark/dev.jsonl, benchmark/test.jsonl, benchmark/challenge.jsonl and evaluation/audit_replay.py. Build the manifest from a clean LF staging directory. Verify exact package bytes separately. Both supplied raw bundles still fail the bundle check with five stale files and a missing sample. Full verification also lacks six release files in this checkout.

**Do not regenerate the manifest from the code-only checkout as a fix.** In a temporary clone, [manifest generation](../evaluation/verify_release.py#L125) omitted all six unavailable adapter files and [full verification](../evaluation/verify_release.py#L186) then returned success. Require the complete expected file set independently of the manifest contents. Keep the separate source-only check for CI.

**Scoring remains split.** Strict audit now fails length stops. Historical event scoring and [policy replay](../evaluation/audit_replay.py#L29) still use the raw prediction independently of stop status. All 892 stored stop reasons are unknown. Preserve historical metrics with explicit labels and require EOS for new release decisions. Refresh challenge and hand-authored strict reports, which lack the new stop, timezone and verb diagnostics.

## Reproduce the late-approval case

Run this in Python from the repository root. It uses the shipped example and no weights.

```python
import json
from datetime import datetime
from pathlib import Path
from inference.scheduler import schedule_events, revalidate_confirmation

source = json.loads(Path("examples/sample_input.json").read_text("utf8"))
output = json.loads(Path("examples/expected_output.json").read_text("utf8"))
decision = schedule_events(output, source["current_user_id"], input_obj=source)[0]
print(decision["preview"]["trigger_at"])
print(revalidate_confirmation(
    decision,
    current_target_revision=None,
    reference_time=datetime.fromisoformat("2026-12-19T14:55:00+05:30"),
))
```

At the reviewed commit the first line shows 14:50 and the second accepts the stale trigger. The next acceptance test should require either a new user choice or a replacement future trigger.
