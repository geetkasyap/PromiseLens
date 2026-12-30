"""CLI replay demo showing PromiseLens v1.0 events -> fail-closed reminder policy engine.

Usage:
  python demo/replay_demo.py --gold benchmark/realworld_ood_probe.jsonl --pred results/final_test/s2_ood.jsonl --limit 12
  python demo/replay_demo.py --gold benchmark/challenge.jsonl --pred results/final_test/s2_challenge.jsonl --ids challenge_00002
  python demo/replay_demo.py --gold benchmark/test.jsonl --pred results/final_test/s2_test.jsonl --ids test_00149 test_00559 test_00355 test_00022
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "inference"))
sys.path.insert(0, str(ROOT / "evaluation"))
from scheduler import DEFAULT_LEAD_MINUTES, schedule_events  # noqa: E402
from validator import parse_and_validate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--pred", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--ids", nargs="*", default=None, help="Optional explicit row IDs to showcase")
    parser.add_argument("--policy-mode", choices=["pilot", "hardened", "legacy_v1"], default="hardened")
    parser.add_argument("--lead-minutes", type=int, default=DEFAULT_LEAD_MINUTES)
    args = parser.parse_args()

    golds = [json.loads(l) for l in args.gold.read_text(encoding="utf-8").splitlines() if l.strip()]
    preds = {}
    if args.pred:
        for l in args.pred.read_text(encoding="utf-8").splitlines():
            if l.strip():
                row = json.loads(l)
                preds[row["id"]] = row.get("raw_prediction", row.get("prediction", ""))

    if args.ids:
        wanted = set(args.ids)
        picked = [r for r in golds if r["id"] in wanted]
    else:
        picked = []
        seen = set()
        for r in golds:
            key = (r["metadata"]["language"], r["metadata"]["category"])
            if r["metadata"]["language"] not in {x["metadata"]["language"] for x in picked} or key not in seen:
                picked.append(r)
                seen.add(key)
            if len(picked) >= args.limit:
                break

    print("=" * 78)
    print(f"PromiseLens v1.0 — Fail-Closed Replay Demo (mode={args.policy_mode}, lead={args.lead_minutes}m)")
    print("=" * 78)
    for r in picked:
        rid = r["id"]
        inp = r["input"]
        meta = r["metadata"]
        print(f"\n[{rid}] lang={meta['language']} | category={meta['category']} | tz={inp['timezone']} | channel={inp['channel']}")
        for m in inp["messages"]:
            qt = f" (quoted: {m['quoted_text'][:50]}...)" if m.get("quoted_text") else ""
            print(f"  {m['speaker_id']} @ {m['timestamp']}: {m['text']}{qt}")
        if args.pred:
            raw = preds.get(rid, "")
            obj, verrs = parse_and_validate(raw, inp)
            if verrs or obj is None:
                print(f"  [MODEL INVALID -> HOLD_FOR_REVIEW] {verrs[:2]}")
                continue
        else:
            obj = r["expected_output"]
        actions = schedule_events(
            obj,
            inp["current_user_id"],
            inp.get("scheduling_policy"),
            lead_minutes=args.lead_minutes,
            input_obj=inp,
            policy_mode=args.policy_mode,
        )
        if not actions:
            print("  -> Policy: NO REMINDER (correctly ignored non-commitment)")
        for a in actions:
            prop = f" | proposed={a['proposed_action']}" if a.get("proposed_action") and a["proposed_action"] != a["action"] else ""
            print(
                f"  -> Policy: {a['action']}{prop} | owner={a['owner_id']} | task='{a['task']}' "
                f"| trigger={a['trigger_at']} | review={a['review_required']} | preserve_old={a.get('preserves_existing_alarm', False)} ({a['reason']})"
            )


if __name__ == "__main__":
    main()
