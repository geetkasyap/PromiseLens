"""Offline release check. Run with Python 3.10+ from the repository root.

Only replays stored predictions. No weights, connectors or notifications.
"""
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
from scheduler import schedule_events


def replay(row):
    data = row["input"]
    obj, error = parse_strict_json(row["raw_prediction"])
    if error or validate_output(obj, data):
        raise ValueError(f"Invalid release prediction {row['id']}")
    return obj, schedule_events(obj, data["current_user_id"], data.get("scheduling_policy"))


def eligible(event, user):
    """Narrow proxy for a new alarm, before reviewing evidence and local time."""
    return (event["operation"] == "CREATE" and event["owner_id"] == user
            and event["commitment_type"] == "FIRM" and event["state"] == "PENDING"
            and not event["conditions"] and not event["review_required"]
            and event["due"]["kind"] == "EXACT")


def audit(split):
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

    counts, actions, languages, misses = Counter(), Counter(), {}, Counter()
    for row in records:  # s2
        obj, decisions = replay(row)
        data = row["input"]
        user = data["current_user_id"]
        gold_events, pred = row["gold"]["events"], obj["events"]
        gold_actions = schedule_events(row["gold"], user, data.get("scheduling_policy"))
        counts["conditional_even_with_gold"] += sum(
            a["action"] == "SCHEDULE" and e["commitment_type"] == "CONDITIONAL"
            for e, a in zip(gold_events, gold_actions, strict=True)
        )
        latest = max(datetime.fromisoformat(m["timestamp"].replace("Z", "+00:00"))
                     for m in data["messages"])
        pairs = match_events(pred, gold_events)
        matched = {j: i for i, j in pairs}
        exact = sum(_event_exact_match(pred[i], gold_events[j]) for i, j in pairs)
        counts.update(rows=1, gold=len(gold_events), predicted=len(pred), matched=len(pairs),
                      event_exact=exact, perfect_rows=int(len(pred) == len(gold_events) == exact),
                      identical_rows=int(obj == row["gold"]))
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
                        if datetime.fromisoformat(decisions[i]["trigger_at"]) > latest:
                            counts["same_deadline_future_trigger"] += 1
                    else:
                        print(row["id"], "deadline mismatch", event["due"]["datetime"],
                              pred[i]["due"]["datetime"])
        for event, action in zip(pred, decisions, strict=True):
            act = action["action"]
            actions[act] += 1
            if act == "SCHEDULE":
                counts["scheduled_" + event["commitment_type"]] += 1
            elif action["review_required"] and act != "HOLD_FOR_REVIEW":
                counts["review_with_" + act] += 1
            if act == "UPDATE" and not action["trigger_at"]:
                counts["update_without_trigger"] += 1
        if split == "ood":
            print(row["id"], "exact", exact, "of", len(gold_events), "identical", obj == row["gold"])
    print(split, counts, actions, "missing", misses, languages, sep="\n")
    return records


if __name__ == "__main__":
    cases = [r for split in ("test", "challenge", "ood") for r in audit(split)]
    times = []
    for _ in range(10):
        for case in cases:
            start = perf_counter_ns()
            replay(case)
            times.append((perf_counter_ns() - start) / 1000)
    times.sort()
    print("Warm parse + validate + decide only, microseconds", len(times),
          {p: times[ceil(len(times) * p / 100) - 1] for p in (50, 95, 99)})
