"""Offline release check & legacy-vs-hardened policy replay.

Run with Python 3.10+ from the repository root:
  python evaluation/audit_replay.py                       # compares legacy_v1 vs hardened policy
  python evaluation/audit_replay.py --policy hardened --assert-safe
  python evaluation/audit_replay.py --policy legacy_v1    # reproduces pre-audit Audit §01-§05 counts

Only replays stored predictions. No weights, connectors or notifications.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from math import ceil
from pathlib import Path
from time import perf_counter_ns

from evaluate import _event_exact_match, evaluate_predictions, match_events
from validator import parse_strict_json, validate_output

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference"))
from scheduler import DEFAULT_LEAD_MINUTES, assert_decision_invariants, ground_prediction, schedule_events  # noqa: E402


def replay(row, policy_mode: str = "legacy_v1"):
    data = row["input"]
    obj, error = parse_strict_json(row["raw_prediction"])
    if error or validate_output(obj, data):
        raise ValueError(f"Invalid release prediction {row['id']}")
    lead = 15 if policy_mode == "legacy_v1" else DEFAULT_LEAD_MINUTES
    return obj, schedule_events(
        obj,
        data["current_user_id"],
        data.get("scheduling_policy"),
        lead_minutes=lead,
        input_obj=data,
        policy_mode=policy_mode,
    )


def eligible(event, user):
    """Narrow proxy for a new alarm, before reviewing evidence and local time."""
    return (
        event["operation"] == "CREATE"
        and event["owner_id"] == user
        and event["commitment_type"] == "FIRM"
        and event["state"] == "PENDING"
        and not event["conditions"]
        and not event["review_required"]
        and event["due"]["kind"] == "EXACT"
    )


def audit(split: str, policy_mode: str = "legacy_v1", assert_safe: bool = False, require_eos: bool = False):
    folder = ROOT / "results/final_test"
    name = "realworld_ood_probe" if split == "ood" else split
    gold = ROOT / "benchmark" / f"{name}.jsonl"
    saved = json.loads((folder / f"s2_{split}_report.json").read_text("utf8"))
    for model, key in [("base", "baseline_overall"), ("s2", "overall")]:
        path = folder / f"{model}_{split}.jsonl"
        report, records = evaluate_predictions(gold, path)
        ids = [json.loads(line)["id"] for line in path.read_text("utf8").splitlines()]
        gold_ids = [json.loads(line)["id"] for line in gold.read_text("utf8").splitlines()]
        assert sorted(ids) == sorted(gold_ids) and len(ids) == len(set(ids))
        assert report["overall"] == saved[key], (split, model, "score changed")
    if require_eos:
        bad_stops = [r["id"] for r in records if r.get("stop_reason") != "eos"]
        if bad_stops:
            raise AssertionError(f"{split}: --require-eos failed ({len(bad_stops)} rows lack stop_reason='eos', legacy v1 predictions record 'unknown')")

    counts, actions, languages, misses = Counter(), Counter(), {}, Counter()
    lead = 15 if policy_mode == "legacy_v1" else DEFAULT_LEAD_MINUTES
    for row in records:  # s2
        obj, decisions = replay(row, policy_mode=policy_mode)
        data = row["input"]
        user = data["current_user_id"]
        gold_events, pred = row["gold"]["events"], obj["events"]
        gold_actions = schedule_events(
            row["gold"],
            user,
            data.get("scheduling_policy"),
            lead_minutes=lead,
            input_obj=data,
            policy_mode=policy_mode,
        )
        counts["conditional_even_with_gold"] += sum(
            a["action"] == "SCHEDULE" and e["commitment_type"] == "CONDITIONAL"
            for e, a in zip(gold_events, gold_actions, strict=True)
        )
        latest = max(datetime.fromisoformat(m["timestamp"].replace("Z", "+00:00")) for m in data["messages"])
        pairs = match_events(pred, gold_events)
        matched = {j: i for i, j in pairs}
        exact = sum(_event_exact_match(pred[i], gold_events[j]) for i, j in pairs)
        counts.update(
            rows=1,
            gold=len(gold_events),
            predicted=len(pred),
            matched=len(pairs),
            event_exact=exact,
            perfect_rows=int(len(pred) == len(gold_events) == exact),
            identical_rows=int(obj == row["gold"]),
        )
        lang = languages.setdefault(row["metadata"]["language"], Counter())
        lang.update(gold=len(gold_events), exact=exact)
        for j, event in enumerate(gold_events):
            if j not in matched:
                misses[row["metadata"].get("subcategory", "?")] += 1
            if eligible(event, user):
                counts["eligible_gold"] += 1
                i = matched.get(j)
                if i is not None and decisions[i]["action"] == "SCHEDULE" and eligible(pred[i], user):
                    counts["eligible_matched"] += 1
                    if event["due"]["datetime"] == pred[i]["due"]["datetime"]:
                        counts["eligible_same_deadline"] += 1
                        if decisions[i]["trigger_at"] and datetime.fromisoformat(decisions[i]["trigger_at"]) > latest:
                            counts["same_deadline_future_trigger"] += 1
                    elif policy_mode == "legacy_v1":
                        print(row["id"], "deadline mismatch", event["due"]["datetime"], pred[i]["due"]["datetime"])
        effective = pred if policy_mode == "legacy_v1" else ground_prediction(obj, data)["events"]
        counts["rows_changed_by_grounding"] += int(pred != effective)
        for event, action in zip(effective, decisions, strict=True):
            if policy_mode in {"hardened", "pilot"}:
                assert_decision_invariants(action)
            act = action["action"]
            actions[act] += 1
            if act == "SCHEDULE":
                counts["scheduled_" + event["commitment_type"]] += 1
                if action["trigger_at"] and datetime.fromisoformat(action["trigger_at"]) <= latest:
                    counts["stale_scheduled_trigger"] += 1
            elif action["review_required"] and act not in {"HOLD_FOR_REVIEW", "HOLD_FOR_CONFIRMATION", "WAITING_ON_OTHER", "HOLD_UNSCHEDULED", "HOLD_TENTATIVE", "WAIT_DEPENDENCY"}:
                counts["review_with_" + act] += 1
            if act == "UPDATE":
                if not action["trigger_at"]:
                    counts["update_without_trigger"] += 1
                if event["commitment_type"] != "FIRM" or event["state"] != "PENDING" or event.get("conditions"):
                    counts["unsafe_conditional_update"] += 1
            if act == "UNBLOCK":
                if not action["trigger_at"] or event["commitment_type"] != "FIRM" or event.get("conditions"):
                    counts["unsafe_conditional_unblock"] += 1
            if act == "HOLD_FOR_CONFIRMATION":
                p_act = action.get("proposed_action") or "UNKNOWN"
                counts["confirm_proposed_" + p_act] += 1
        if split == "ood" and policy_mode == "legacy_v1":
            print(row["id"], "exact", exact, "of", len(gold_events), "identical", obj == row["gold"])

    if assert_safe and policy_mode in {"hardened", "pilot"}:
        assert counts["conditional_even_with_gold"] == 0, f"{split}: conditional gold alarm!"
        assert counts["scheduled_CONDITIONAL"] == 0, f"{split}: conditional pred alarm!"
        assert counts["scheduled_TENTATIVE"] == 0, f"{split}: tentative pred alarm!"
        assert counts["stale_scheduled_trigger"] == 0, f"{split}: stale trigger scheduled!"
        assert counts["update_without_trigger"] == 0, f"{split}: triggerless UPDATE emitted!"
        assert counts["unsafe_conditional_update"] == 0, f"{split}: unsafe conditional UPDATE emitted!"
        assert counts["unsafe_conditional_unblock"] == 0, f"{split}: unsafe conditional UNBLOCK emitted!"
        if policy_mode == "pilot":
            assert actions.get("SCHEDULE", 0) == 0, f"{split}: pilot must not emit SCHEDULE!"
            assert actions.get("UPDATE", 0) == 0, f"{split}: pilot must not emit UPDATE!"
            assert actions.get("COMPLETE", 0) == 0, f"{split}: pilot must not emit COMPLETE!"
            assert actions.get("CANCEL", 0) == 0, f"{split}: pilot must not emit CANCEL!"
            assert actions.get("DELEGATE", 0) == 0, f"{split}: pilot must not emit DELEGATE!"
        mixed = [k for k in counts if k.startswith("review_with_")]
        assert not mixed, f"{split}: review mixed with mutation: {mixed}"

    print(f"[{split} | {policy_mode}]", counts, actions, sep="\n")
    if policy_mode == "legacy_v1":
        print("missing", misses, languages, sep="\n")
    return records, dict(counts), dict(actions)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["both", "legacy_v1", "hardened", "pilot"], default="both")
    parser.add_argument("--assert-safe", action="store_true")
    parser.add_argument("--require-eos", action="store_true", help="Fail if predictions lack stop_reason='eos' (historical v1 rows are 'unknown')")
    args = parser.parse_args()

    modes = ["legacy_v1", "hardened", "pilot"] if args.policy == "both" else [args.policy]
    last_cases = []
    for mode in modes:
        print(f"\n==================== POLICY MODE: {mode} ====================")
        last_cases = []
        for split in ("test", "challenge", "ood"):
            recs, _, _ = audit(split, policy_mode=mode, assert_safe=args.assert_safe, require_eos=args.require_eos)
            last_cases.extend(recs)

    bench_mode = "hardened" if "hardened" in modes else modes[-1]
    times = []
    for _ in range(10):
        for case in last_cases:
            start = perf_counter_ns()
            replay(case, policy_mode=bench_mode)
            times.append((perf_counter_ns() - start) / 1000)
    times.sort()
    print(
        f"\nWarm parse + validate + decide ({bench_mode}), microseconds ({len(times)} calls):",
        {p: round(times[ceil(len(times) * p / 100) - 1], 1) for p in (50, 95, 99)},
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
