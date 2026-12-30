"""Comprehensive dataset & benchmark quality auditor for PromiseLens (Audit §§06–07).

Checks beyond JSON Schema conformance:
1. Within-split & cross-split normalized speaker+text duplicate fingerprints
2. Template-masking overlap against training task objects
3. Native-script Unicode coverage (Arabic U+0600..06FF, Indic U+0900..0D7F)
4. Homogeneity / shortcut diagnostics (single user ID, participant counts, message counts,
   edited messages, same-owner multi-event rows, date span, due.window coverage)
5. Label-defect detectors:
   - Native-script tomorrow words (`ನಾಳೆ`, `നാളെ`) paired with same-day labels
   - Past exact CREATE deadlines (e.g., EOD resolved to 18:00 after a 22:00+ message)
   - Missing antecedent single-message rows (no task noun visible)
   - Non-English `Send ...` verb mismatches
   - Missing lifecycle operations per split (e.g., `MARK_BLOCKED` absent in challenge)
6. Optional Draft 2020-12 JSON Schema validation via `jsonschema` when installed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_RANGES: dict[str, re.Pattern[str]] = {
    "hi-en": re.compile(r"[\u0900-\u097F]"),
    "te-en": re.compile(r"[\u0C00-\u0C7F]"),
    "ta-en": re.compile(r"[\u0B80-\u0BFF]"),
    "kn-en": re.compile(r"[\u0C80-\u0CFF]"),
    "ml-en": re.compile(r"[\u0D00-\u0D7F]"),
    "ar-en": re.compile(r"[\u0600-\u06FF]"),
}
INDIC_AR_RE = re.compile(r"[\u0600-\u06FF\u0900-\u0D7F]")
TOMORROW_NATIVE = ("ನಾಳೆ", "നാളെ", "రేపు", "நாளை", "بكرة", "بكره")
TOMORROW_ASCII = ("tomorrow", "repu", "nale", "naale", "nalaikku", "naalaikku", "mañana", "manana", "bokra")
NON_SEND_VERBS = (
    "prepare", "review", "update", "finish", "complete", "submit", "check",
    "verify", "draft", "schedule", "call", "fix", "sign", "pay", "book",
    "deploy", "calibrate", "renew",
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fingerprint(row: dict[str, Any]) -> str:
    texts = [
        f"{m.get('speaker_id', '')}:{' '.join(m.get('text', '').lower().split())}"
        for m in row["input"].get("messages", [])
    ]
    return hashlib.sha1(" || ".join(texts).encode("utf-8")).hexdigest()


def _extract_known_objects(rows: list[dict[str, Any]]) -> list[str]:
    objs: set[str] = set()
    for r in rows:
        for e in r["expected_output"].get("events", []):
            t = re.sub(r"\s*\(v\d+\)\s*$", "", e.get("task", "").strip()).lower()
            parts = t.split(" the ", 1)
            if len(parts) == 2 and len(parts[1]) >= 4:
                objs.add(parts[1])
            elif len(t.split()) >= 2:
                objs.add(" ".join(t.split()[1:]))
    return sorted(objs, key=len, reverse=True)


def _masked_fp(row: dict[str, Any], obj_list: list[str]) -> str:
    segs = []
    for m in row["input"].get("messages", []):
        txt = m.get("text", "").lower().strip()
        for o in obj_list:
            if o in txt:
                txt = txt.replace(o, "#")
        segs.append(f"{m.get('speaker_id', '')}:{txt}")
    return " || ".join(segs)


def _has_tomorrow_conflict(row: dict[str, Any]) -> list[str]:
    msgs = row["input"].get("messages", [])
    evs = row["expected_output"].get("events", [])
    if len(evs) != 1:
        return []
    ev = evs[0]
    if ev.get("operation") != "CREATE":
        return []
    mdate = max(datetime.fromisoformat(m["timestamp"].replace("Z", "+00:00")) for m in msgs).date().isoformat()
    due = ev.get("due", {})
    edate = (due.get("datetime") or due.get("date") or "")[:10]
    if edate != mdate:
        return []
    ev_ids = set(ev.get("evidence_message_ids", []))
    combined = " ".join(m.get("text", "") for m in msgs if m.get("id") in ev_ids)
    low = combined.lower()
    hits = []
    for t in TOMORROW_NATIVE:
        if t in combined:
            hits.append(t)
    if not hits:
        for t in TOMORROW_ASCII:
            if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", low):
                hits.append(t)
    return hits


def _has_jsonschema_errors(rows: list[dict[str, Any]]) -> dict[str, int] | None:
    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        return None
    in_schema = json.loads((ROOT / "schema/promiselens_v1.0.input.schema.json").read_text(encoding="utf-8"))
    out_schema = json.loads((ROOT / "schema/promiselens_v1.0.output.schema.json").read_text(encoding="utf-8"))
    vi = Draft202012Validator(in_schema)
    vo = Draft202012Validator(out_schema)
    in_errs = sum(1 for r in rows if any(True for _ in vi.iter_errors(r["input"])))
    out_errs = sum(1 for r in rows if any(True for _ in vo.iter_errors(r["expected_output"])))
    return {"input_schema_errors": in_errs, "output_schema_errors": out_errs}


def audit_splits(split_paths: dict[str, Path], train_keys: tuple[str, ...] = ("train", "train_v2")) -> dict[str, Any]:
    data = {name: _load_jsonl(p) for name, p in split_paths.items()}
    all_ops = set(json.loads((ROOT / "schema/ontology.json").read_text(encoding="utf-8"))["operations"])
    all_objs = _extract_known_objects([r for rows in data.values() for r in rows])
    train_masked = {
        _masked_fp(r, all_objs)
        for k in train_keys
        if k in data
        for r in data[k]
    }
    fp_sets = {name: [_fingerprint(r) for r in rows] for name, rows in data.items()}

    report: dict[str, Any] = {"splits": {}, "cross_split_fingerprint_overlap": {}}
    for name, rows in data.items():
        fps = fp_sets[name]
        users = sorted({r["input"]["current_user_id"] for r in rows})
        parts = Counter(len(r["input"]["participants"]) for r in rows)
        msgs = Counter(len(r["input"]["messages"]) for r in rows)
        edited = sum(1 for r in rows if any(m.get("edited") for m in r["input"]["messages"]))
        native = sum(1 for r in rows if any(INDIC_AR_RE.search(m.get("text", "")) for m in r["input"]["messages"]))
        native_by_lang = {
            lc: sum(
                1
                for r in rows
                if r["metadata"].get("language") == lc
                and any(pat.search(m.get("text", "")) for m in r["input"]["messages"])
            )
            for lc, pat in SCRIPT_RANGES.items()
        }
        missing_native_langs = [lc for lc, cnt in native_by_lang.items() if cnt == 0 and any(r["metadata"].get("language") == lc for r in rows)]
        same_owner_multi = sum(
            1
            for r in rows
            if len(r["expected_output"]["events"]) > 1
            and len({e["owner_id"] for e in r["expected_output"]["events"]}) == 1
        )
        dates = sorted({
            max(datetime.fromisoformat(m["timestamp"].replace("Z", "+00:00")) for m in r["input"]["messages"]).date().isoformat()
            for r in rows
        })
        windows = Counter()
        ops = Counter()
        past_exact = []
        tomorrow_bugs = []
        missing_antecedent = []
        verb_mismatches = []

        for r in rows:
            latest = max(datetime.fromisoformat(m["timestamp"].replace("Z", "+00:00")) for m in r["input"]["messages"])
            evs = r["expected_output"]["events"]
            msg_blob = " ".join(m.get("text", "") for m in r["input"]["messages"]).lower()
            for e in evs:
                ops[e["operation"]] += 1
                d = e["due"]
                if d.get("window"):
                    windows[d["window"]] += 1
                if e["operation"] == "CREATE" and d.get("kind") == "EXACT" and d.get("datetime"):
                    dd = datetime.fromisoformat(d["datetime"].replace("Z", "+00:00"))
                    if dd <= latest:
                        past_exact.append(r["id"])
                if e.get("task", "").lower().startswith("send "):
                    tl = e["task"].lower()
                    if any(re.search(rf"\b{v}\b", msg_blob) and v not in tl for v in NON_SEND_VERBS):
                        verb_mismatches.append(r["id"])
                if len(r["input"]["messages"]) == 1 and not r["input"].get("existing_commitments"):
                    nouns = [
                        w for w in re.findall(r"[a-z]{4,}", e.get("task", "").lower())
                        if w not in {"send", "share", "give", "make", "with", "that", "this", "from", "review", "update", "draft", "report"}
                    ]
                    if nouns and not any(w in msg_blob for w in nouns):
                        missing_antecedent.append(r["id"])
            tb = _has_tomorrow_conflict(r)
            if tb:
                tomorrow_bugs.append({"id": r["id"], "lang": r["metadata"]["language"], "tokens": tb})

        masked_hits = sum(1 for r in rows if _masked_fp(r, all_objs) in train_masked) if name not in train_keys else None
        schema_res = _has_jsonschema_errors(rows)
        report["splits"][name] = {
            "rows": len(rows),
            "within_split_dupes": len(fps) - len(set(fps)),
            "template_masked_overlap_with_train": masked_hits,
            "current_user_ids": users,
            "participant_counts": dict(sorted(parts.items())),
            "message_counts": dict(sorted(msgs.items())),
            "edited_messages": edited,
            "same_owner_multi_event_rows": same_owner_multi,
            "native_script_rows": native,
            "native_script_rate": round(native / len(rows), 4) if rows else 0.0,
            "native_script_by_language": native_by_lang,
            "languages_with_zero_native_script": missing_native_langs,
            "distinct_dates": len(dates),
            "date_range": [dates[0], dates[-1]] if dates else [],
            "due_windows": dict(windows.most_common()),
            "missing_due_windows": sorted({"morning", "afternoon", "evening", "night", "after_lunch", "eod", "eow"} - set(windows)),
            "operations": dict(ops.most_common()),
            "missing_operations": sorted(all_ops - set(ops)),
            "past_exact_create_count": len(past_exact),
            "past_exact_create_ids": past_exact[:20],
            "tomorrow_same_day_defect_count": len(tomorrow_bugs),
            "tomorrow_same_day_defects": tomorrow_bugs[:20],
            "missing_antecedent_count": len(missing_antecedent),
            "missing_antecedent_ids": missing_antecedent[:20],
            "send_verb_heuristic_mismatch_count": len(verb_mismatches),
            "draft_2020_12_schema": schema_res,
        }

    names = list(data.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ov = len(set(fp_sets[a]) & set(fp_sets[b]))
            if ov > 0:
                report["cross_split_fingerprint_overlap"][f"{a}__{b}"] = ov
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Deep dataset/benchmark QA audit for PromiseLens")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    split_paths = {
        "train": ROOT / "data/train.jsonl",
        "train_v2": ROOT / "data/train_v2_2000.jsonl",
        "pilot_150": ROOT / "data/pilot_150.jsonl",
        "dev": ROOT / "benchmark/dev.jsonl",
        "test": ROOT / "benchmark/test.jsonl",
        "challenge": ROOT / "benchmark/challenge.jsonl",
        "ood": ROOT / "benchmark/realworld_ood_probe.jsonl",
    }
    present = {k: v for k, v in split_paths.items() if v.exists()}
    rep = audit_splits(present)
    txt = json.dumps(rep, indent=2, ensure_ascii=False)
    print(txt)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
