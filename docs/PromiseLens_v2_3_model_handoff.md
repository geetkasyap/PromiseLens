# PromiseLens 2.3 model handoff

**Start Windows integration in confirmation mode.** The current adapter remains Stage 2. This update changes the prompt, evidence checks, scheduling policy, training data and evaluation tools. The three reported errors were replayed from saved generations. A new checkpoint has yet to be trained.

## What the user sees

| Conversation | Saved Stage 2 output | Corrected suggestion |
| --- | --- | --- |
| Hindi, `ood_10` | No event | Review the document. Timing unknown. Ask the user before setting a time. |
| Telugu, `ood_03` | Same evening, Ravi approves the scope | Morning of 21 December 2026, before lunch, pending Ravi's approval. No precise time or invented approval object. |
| Tamil, `ood_05` | Evening, conditional on receiving a bill | Tentative for the night of 20 December. No invented dependency. |

All three block state changes and expose no trigger, even with a configured window. The Hindi recovery is deliberately narrow. It only covers a single first-person review promise about a recognized document in a two-person thread with no existing commitments. For this utterance I interpreted “kal wala” as describing the document. The original gold uses AMBIGUOUS. The suggestion uses UNSPECIFIED and requires review. A fluent annotator should settle that distinction. The Telugu suggestion also adds review because a correction was necessary. Those two differences still count against the original metric. No benchmark label was edited.

## Evidence and limits

| Saved split | Conversations | Raw event matches | After evidence checks | Exact task, recipients and trigger on new alarm previews |
| --- | ---: | ---: | ---: | ---: |
| Synthetic test | 720 | 541/574 | 541/574 | 85 of 97 expected, 92 proposed |
| Challenge | 160 | 124/131 | 124/131 | 17 of 19 expected, 17 proposed |
| Hand-authored regression | 12 | 4/9 | 5/9 | 0 of 1 expected, 1 proposed |

The event column uses the existing relaxed task and condition matcher. Unmatched gold events on the small probe fell from one to zero. On the synthetic test, 17 gold events still had no match. The preview check is deliberately stricter. It matches the operation, owner, task text ignoring case, recipients and trigger. The probe's one alarm had the right deadline but said “Push the patch” instead of naming the auth token bug. Four synthetic test differences were “send” versus “share”. Other differences include conflicting verbs and known day-label errors. These counts are diagnostics, not estimates of customer error rates. The extra review count compares review holds with reference review flags. Some holds correctly reject unsafe reference data.

On the i5-1235U, warm parse, validation and hardened scheduling took 1.77 ms at p95 in one 8,920-call run. The timing excludes model loading, generation, storage, UI and delivery. Historical generations have no EOS metadata. They cannot pass a fresh release gate. The old probe guided the fixes, so use the [independent evaluation protocol](P1_HOLDOUT_AND_ANNOTATION_PROTOCOL.md) for accuracy claims.

## Run locally

From the repository root with Python 3.10 or later and IANA timezone data available, run

```sh
python -m unittest discover -s tests
python evaluation/audit_replay.py --policy both --assert-safe
python data/reliability.py
python evaluation/evaluate.py --gold benchmark/realworld_ood_probe.jsonl --pred results/final_test/s2_ood.jsonl --strict-audit --strict-timezone --decision-audit --out release/reliability/probe.json
python evaluation/verify_release.py --verify-source RELEASE_MANIFEST.json
```

The local reference adapter was copied from the Kaggle bundle into the ignored `release/adapter_s2` directory. The weights match the earlier SHA-256. The tokenizer, template and configuration matched after LF normalization. The bundle's README differs from the older manifest. The refreshed manifest describes this local assembly. Original bundles and published files are unchanged.

## Train one candidate

Use a CUDA GPU environment with PyTorch, Transformers with Qwen3.5 support, PEFT, Accelerate, bitsandbytes, Hugging Face Hub and access to the Qwen base. The local machine has CPU-only PyTorch. The base was absent and the Hugging Face TLS connection failed. No GPU training or live inference was verified here.

The local GPU kit contains source and the reference adapter. Extract it on the GPU host and run from its root. The output path must be writable and separate from the reference.

```sh
python evaluation/verify_release.py --verify RELEASE_MANIFEST.json
python training/run_kaggle_gpu.py --work-dir . --adapter-in release/adapter_s2 --output-dir ./experiment --epochs 2
```

For a read-only mount, use an output path such as `/kaggle/working/experiment`. Supply `--base-revision` with a 40-character commit to reproduce a specific run. Otherwise the runner resolves the upstream commit once and passes that SHA to training and every evaluation. The original release did not record its base commit. A fresh paired comparison uses the same current prompt and base for both adapters.

The recipe uses 144 synthetic code-mixed and native-script examples from 36 families plus 240 filtered rehearsal examples. The 30 synthetic development conversations use separate wording and objects. Exact normalized conversation fingerprints are checked against existing training and benchmark files. This does not guarantee independence of meaning. With the supplied tokenizer and chat template, the longest training sequence measured 1,264 of 1,280 tokens. The longest completion was 299 tokens including EOS. Overlength examples abort training.

Inspect `experiment/candidate/run_manifest.json` and the three paired reports for informal development, the broader development set and the historical probe. Compare raw and corrected metrics by language, missed events, wrong deadlines or conditions, review burden and new alarm previews. Verify that gains survive a sealed fluent-speaker comparison, including negatives and edits, before promoting a candidate. The runner leaves the reference intact. No automatic promotion or publication occurs.

## Windows integration contract

1. Validate the input. Accept only a complete EOS generation that passes strict JSON, identity and time checks. Use `parsed_output` for raw diagnostics, `grounded_output` for review and `policy_decisions` for permitted actions. Avoid logging message text.
2. Keep `pilot` enabled. A correction can generate a review suggestion only. `HOLD_FOR_CONFIRMATION` exposes a preview. Other holds have no trigger. Show the exact source wording beside the suggested task. A hold preserves the current alarm.
3. Supply trusted source and target revisions separately from the chat. Before committing an approval, reload the rows, supply `current_source_revision` to `prepare_atomic_commit`, and recheck any dependency using verified local evidence. Persist the consumed decision ID with the alarm change in a single transaction. The Python helper is an in-memory reference.
4. Validate the exact quantized Windows build against the same conversations. Measure cold load, warm and cold time to validated suggestion, p95 latency under office load, peak memory and battery impact. Keep automatic actions disabled while independent accuracy and device measurements remain open.
