"""PromiseLens v1.0 dataset & output QA validator (zero required third-party deps)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment]
    ZoneInfoNotFoundError = Exception  # type: ignore[assignment]

SCHEMA_DIR = Path(__file__).resolve().parent.parent / "schema"
ONTOLOGY = json.loads((SCHEMA_DIR / "ontology.json").read_text(encoding="utf-8"))

VALID_OPS = set(ONTOLOGY["operations"])
VALID_TYPES = set(ONTOLOGY["commitment_types"])
VALID_STATES = set(ONTOLOGY["states"])
VALID_DUE_KINDS = set(ONTOLOGY["due_kinds"])
VALID_OP_STATES = {k: set(v) for k, v in ONTOLOGY["valid_operation_states"].items()}
VALID_TRANSITIONS = {k: set(v) for k, v in ONTOLOGY["valid_state_transitions"].items()}
VALID_WINDOWS = {"morning", "afternoon", "evening", "night", "after_lunch", "eod", "eow", None}

ISO_DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?(Z|[+-]\d{2}:\d{2})$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Fail-closed resource & contract guards (single source of truth across CLI, eval, and policy)
MAX_RAW_OUTPUT_BYTES = 65_536
MAX_INPUT_BYTES = 262_144
MAX_JSON_DEPTH = 32
MAX_EVENTS_PER_OUTPUT = 64
DEFAULT_MAX_PROMPT_TOKENS = 1500
DEFAULT_MAX_NEW_TOKENS = 320

EVENT_REQUIRED_KEYS = {
    "operation",
    "target_commitment_id",
    "owner_id",
    "recipient_ids",
    "task",
    "commitment_type",
    "state",
    "due",
    "conditions",
    "evidence_message_ids",
    "review_required",
}
DUE_REQUIRED_KEYS = {"kind", "datetime", "date", "window", "expression", "timezone"}


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate_json_key:{k}")
        obj[k] = v
    return obj


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"nonfinite_json_number:{token}")


def _check_json_depth(val: Any, max_depth: int = MAX_JSON_DEPTH) -> bool:
    stack: list[tuple[Any, int]] = [(val, 0)]
    while stack:
        cur, d = stack.pop()
        if d > max_depth:
            return False
        if isinstance(cur, float) and not math.isfinite(cur):
            return False
        if isinstance(cur, dict):
            for v in cur.values():
                stack.append((v, d + 1))
        elif isinstance(cur, list):
            for v in cur:
                stack.append((v, d + 1))
    return True


def _is_hashable_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val)


def validate_timezone_name(tz_name: str) -> str | None:
    """Return error string if timezone name is invalid/unknown, else None."""
    if not isinstance(tz_name, str) or not tz_name.strip():
        return "empty_timezone"
    if tz_name in {"UTC", "Z"}:
        return None
    if ZoneInfo is not None:
        try:
            ZoneInfo(tz_name)
            return None
        except (ZoneInfoNotFoundError, ValueError):
            return f"unknown_timezone:{tz_name!r}"
    # Fallback syntax check only if zoneinfo is unavailable
    if not re.match(r"^[A-Za-z_]+(?:/[A-Za-z0-9_+\-]+)+$", tz_name):
        return f"invalid_timezone_format:{tz_name!r}"
    return None


def check_datetime_tz_consistency(dt_str: str, tz_name: str | None) -> tuple[bool, list[str]]:
    """Parse ISO-8601 datetime with offset; detect offset mismatch, DST fold/gap, or overflow."""
    flags: list[str] = []
    if not isinstance(dt_str, str) or not ISO_DT_RE.match(dt_str):
        return False, ["invalid_iso_datetime"]
    try:
        dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
    except ValueError:
        return False, ["unparseable_iso_datetime"]
    if dt.tzinfo is None:
        return False, ["missing_tz_offset"]
    try:
        _ = dt.astimezone(timezone.utc)
    except (OverflowError, ValueError):
        return False, ["out_of_range_datetime"]
    if tz_name and ZoneInfo is not None:
        tz_err = validate_timezone_name(tz_name)
        if tz_err is not None:
            return False, [tz_err]
        zi = timezone.utc if tz_name in {"UTC", "Z"} else ZoneInfo(tz_name)
        try:
            naive = dt.replace(tzinfo=None)
            dt_f0 = naive.replace(tzinfo=zi, fold=0)
            dt_f1 = naive.replace(tzinfo=zi, fold=1)
            off0 = dt_f0.utcoffset()
            off1 = dt_f1.utcoffset()
            rt0 = dt_f0.astimezone(timezone.utc).astimezone(zi).replace(tzinfo=None)
            rt1 = dt_f1.astimezone(timezone.utc).astimezone(zi).replace(tzinfo=None)
            if rt0 != naive and rt1 != naive:
                flags.append("dst_nonexistent_local_time")
            elif off0 != off1 and dt_f0.astimezone(timezone.utc) != dt_f1.astimezone(timezone.utc):
                flags.append("dst_ambiguous_fold_time")
            expected_off = dt.astimezone(zi).utcoffset()
            if dt.utcoffset() != expected_off:
                flags.append(f"timezone_offset_mismatch:got={dt.utcoffset()},expected={expected_off}")
        except (OverflowError, ValueError):
            return False, ["out_of_range_datetime"]
    return True, flags


def validate_input(input_obj: Any, *, strict_timezone: bool = True) -> list[str]:
    """Validate PromiseLens v1.0 input payload before policy evaluation (never crashes)."""
    errors: list[str] = []
    if not isinstance(input_obj, dict):
        return ["input must be a JSON object"]
    if not _check_json_depth(input_obj, MAX_JSON_DEPTH):
        return ["input exceeds maximum nesting depth or contains non-finite numbers"]
    if input_obj.get("schema_version") != "1.0":
        errors.append(f"input.schema_version invalid: {input_obj.get('schema_version')!r}")
    tz_name = input_obj.get("timezone")
    if not _is_hashable_str(tz_name):
        errors.append("input.timezone must be non-empty string")
    elif strict_timezone:
        tz_err = validate_timezone_name(tz_name)
        if tz_err is not None:
            errors.append(f"input.timezone invalid: {tz_err}")

    parts = input_obj.get("participants")
    part_ids: set[str] = set()
    if not isinstance(parts, list) or not parts:
        errors.append("input.participants must be non-empty list")
    else:
        for i, p in enumerate(parts):
            if not isinstance(p, dict) or not _is_hashable_str(p.get("id")):
                errors.append(f"input.participants[{i}].id must be non-empty string")
                continue
            pid = p["id"]
            if pid in part_ids:
                errors.append(f"input.participants duplicate id: {pid!r}")
            part_ids.add(pid)

    cur_uid = input_obj.get("current_user_id")
    if not _is_hashable_str(cur_uid):
        errors.append("input.current_user_id must be non-empty string")
    elif part_ids and cur_uid not in part_ids:
        errors.append(f"input.current_user_id unknown participant: {cur_uid!r}")

    msgs = input_obj.get("messages")
    msg_ids: set[str] = set()
    if not isinstance(msgs, list) or not msgs:
        errors.append("input.messages must be non-empty list")
    else:
        for i, m in enumerate(msgs):
            if not isinstance(m, dict):
                errors.append(f"input.messages[{i}] must be object")
                continue
            mid = m.get("id")
            if not _is_hashable_str(mid):
                errors.append(f"input.messages[{i}].id must be non-empty string")
            elif mid in msg_ids:
                errors.append(f"input.messages duplicate id: {mid!r}")
            else:
                msg_ids.add(mid)
            sp = m.get("speaker_id")
            if not _is_hashable_str(sp):
                errors.append(f"input.messages[{i}].speaker_id must be non-empty string")
            elif part_ids and sp not in part_ids:
                errors.append(f"input.messages[{i}].speaker_id unknown participant: {sp!r}")
            ts = m.get("timestamp")
            ok_ts, ts_flags = check_datetime_tz_consistency(ts, None)
            if not ok_ts:
                errors.append(f"input.messages[{i}].timestamp invalid: {ts_flags[0]} ({ts!r})")
            if not isinstance(m.get("text"), str):
                errors.append(f"input.messages[{i}].text must be string")

    existing = input_obj.get("existing_commitments")
    if not isinstance(existing, list):
        errors.append("input.existing_commitments must be list")
    else:
        allowed_existing_keys = {
            "id", "owner_id", "recipient_ids", "task", "commitment_type",
            "state", "due", "conditions", "source_channel",
        }
        seen_cids: set[str] = set()
        for i, c in enumerate(existing):
            prefix = f"input.existing_commitments[{i}]"
            if not isinstance(c, dict) or not _is_hashable_str(c.get("id")):
                errors.append(f"{prefix}.id must be non-empty string")
                continue
            cid = c["id"]
            if cid in seen_cids:
                errors.append(f"input.existing_commitments duplicate id: {cid!r}")
            seen_cids.add(cid)
            extra_ck = set(c.keys()) - allowed_existing_keys
            if extra_ck:
                errors.append(f"{prefix} unexpected keys (put revisions in local_context): {sorted(extra_ck)}")
            c_owner = c.get("owner_id")
            if not _is_hashable_str(c_owner):
                errors.append(f"{prefix}.owner_id must be non-empty string")
            elif part_ids and c_owner not in part_ids:
                errors.append(f"{prefix}.owner_id unknown participant: {c_owner!r}")
            c_recips = c.get("recipient_ids")
            if not isinstance(c_recips, list) or not all(_is_hashable_str(r) for r in c_recips):
                errors.append(f"{prefix}.recipient_ids must be list of non-empty strings")
            elif part_ids:
                unk = set(c_recips) - part_ids
                if unk:
                    errors.append(f"{prefix}.recipient_ids unknown participants: {sorted(unk)}")
            if not isinstance(c.get("task"), str) or not (2 <= len(c["task"].strip()) <= 200):
                errors.append(f"{prefix}.task must be 2..200 chars")
            c_type = c.get("commitment_type")
            if not isinstance(c_type, str) or c_type not in VALID_TYPES:
                errors.append(f"{prefix}.commitment_type invalid: {c_type!r}")
            c_state = c.get("state")
            if not isinstance(c_state, str) or c_state not in VALID_STATES:
                errors.append(f"{prefix}.state invalid: {c_state!r}")
            c_conds = c.get("conditions")
            if not isinstance(c_conds, list) or not all(isinstance(x, str) and x.strip() for x in c_conds):
                errors.append(f"{prefix}.conditions must be list of non-empty strings")
            c_due = c.get("due")
            if not isinstance(c_due, dict) or set(c_due.keys()) != DUE_REQUIRED_KEYS:
                errors.append(f"{prefix}.due must be object with keys {sorted(DUE_REQUIRED_KEYS)}")
            else:
                dk = c_due.get("kind")
                if not isinstance(dk, str) or dk not in VALID_DUE_KINDS:
                    errors.append(f"{prefix}.due.kind invalid: {dk!r}")
                if c_due.get("datetime") is not None:
                    ok_cd, cd_flags = check_datetime_tz_consistency(c_due["datetime"], None)
                    if not ok_cd:
                        errors.append(f"{prefix}.due.datetime invalid: {cd_flags[0]}")
                if c_due.get("timezone") is not None and strict_timezone and isinstance(c_due.get("timezone"), str):
                    tz_e = validate_timezone_name(c_due["timezone"])
                    if tz_e is not None:
                        errors.append(f"{prefix}.due.timezone invalid: {tz_e}")

    trusted = input_obj.get("trusted_evidence")
    if trusted is not None:
        if not isinstance(trusted, list):
            errors.append("input.trusted_evidence must be list")
        else:
            for i, te in enumerate(trusted):
                if not isinstance(te, dict):
                    errors.append(f"input.trusted_evidence[{i}] must be object")
                    continue
                for rk in ("type", "commitment_id", "detail"):
                    if not _is_hashable_str(te.get(rk)):
                        errors.append(f"input.trusted_evidence[{i}].{rk} must be non-empty string")

    return errors


def parse_strict_json(raw: str, max_bytes: int = MAX_RAW_OUTPUT_BYTES) -> tuple[Any | None, str | None]:
    """Strict JSON parse: rejects fences, prose, duplicate keys, NaN/Inf, deep nesting, oversized input."""
    if not isinstance(raw, str):
        return None, "output_not_string"
    if len(raw.encode("utf-8", errors="replace")) > max_bytes:
        return None, f"payload_too_large:>{max_bytes}_bytes"
    stripped = raw.strip()
    if not stripped:
        return None, "empty_output"
    if stripped.startswith("```") or not stripped.startswith("{") or not stripped.endswith("}"):
        return None, "non_raw_json_or_fence"
    try:
        obj = json.loads(
            stripped,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
        )
    except ValueError as exc:
        msg = str(exc)
        if msg.startswith(("duplicate_json_key:", "nonfinite_json_number:")):
            return None, msg
        return None, f"json_decode_error: {getattr(exc, 'msg', msg)}"
    except RecursionError:
        return None, "json_nesting_too_deep"
    if not isinstance(obj, dict):
        return None, "top_level_not_object"
    if not _check_json_depth(obj, MAX_JSON_DEPTH):
        return None, "json_depth_or_nonfinite_exceeded"
    return obj, None


def validate_output(
    output: Any,
    input_obj: dict[str, Any] | None = None,
    *,
    strict_timezone: bool = False,
) -> list[str]:
    """Return list of validation error strings (empty list means valid). Never crashes on malformed types."""
    errors: list[str] = []
    if not isinstance(output, dict):
        return ["output must be a JSON object"]
    if not _check_json_depth(output, MAX_JSON_DEPTH):
        return ["output exceeds maximum nesting depth or contains non-finite numbers"]
    if set(output.keys()) != {"schema_version", "events"}:
        extra = set(output.keys()) - {"schema_version", "events"}
        missing = {"schema_version", "events"} - set(output.keys())
        if missing:
            errors.append(f"missing top-level keys: {sorted(missing)}")
        if extra:
            errors.append(f"unexpected top-level keys: {sorted(extra)}")
    if output.get("schema_version") != "1.0":
        errors.append(f"invalid schema_version: {output.get('schema_version')!r}")
    events = output.get("events")
    if not isinstance(events, list):
        errors.append("events must be a list")
        return errors
    if len(events) > MAX_EVENTS_PER_OUTPUT:
        errors.append(f"events exceeds max count {MAX_EVENTS_PER_OUTPUT}: got {len(events)}")
        return errors

    participant_ids: set[str] | None = None
    msg_ids: set[str] | None = None
    existing_map: dict[str, dict[str, Any]] | None = None
    if input_obj is not None:
        if not isinstance(input_obj, dict):
            return ["input_obj must be a JSON object"]
        raw_parts = input_obj.get("participants", [])
        if isinstance(raw_parts, list):
            participant_ids = {
                p["id"] for p in raw_parts if isinstance(p, dict) and _is_hashable_str(p.get("id"))
            }
        raw_msgs = input_obj.get("messages", [])
        if isinstance(raw_msgs, list):
            msg_ids = {
                m["id"] for m in raw_msgs if isinstance(m, dict) and _is_hashable_str(m.get("id"))
            }
        raw_existing = input_obj.get("existing_commitments", [])
        if isinstance(raw_existing, list):
            existing_map = {
                c["id"]: c for c in raw_existing if isinstance(c, dict) and _is_hashable_str(c.get("id"))
            }

    seen_non_create_targets: set[tuple[str, str]] = set()
    for idx, ev in enumerate(events):
        prefix = f"events[{idx}]"
        if not isinstance(ev, dict):
            errors.append(f"{prefix} must be an object")
            continue
        keys = set(ev.keys())
        missing = EVENT_REQUIRED_KEYS - keys
        extra = keys - EVENT_REQUIRED_KEYS
        if missing:
            errors.append(f"{prefix} missing keys: {sorted(missing)}")
        if extra:
            errors.append(f"{prefix} unexpected keys: {sorted(extra)}")

        op = ev.get("operation")
        op_valid = isinstance(op, str) and op in VALID_OPS
        if not op_valid:
            errors.append(f"{prefix}.operation invalid: {op!r}")

        target_id = ev.get("target_commitment_id")
        state = ev.get("state")
        state_str = state if isinstance(state, str) else None
        if op_valid and op == "CREATE":
            if target_id is not None:
                errors.append(f"{prefix}.target_commitment_id must be null for CREATE")
        elif op_valid:
            if not _is_hashable_str(target_id):
                errors.append(f"{prefix}.target_commitment_id required string for {op}")
            elif existing_map is not None:
                if target_id not in existing_map:
                    errors.append(f"{prefix}.target_commitment_id invented/missing: {target_id!r}")
                else:
                    prev_state = existing_map[target_id].get("state")
                    if (
                        isinstance(prev_state, str)
                        and prev_state in VALID_TRANSITIONS
                        and state_str not in VALID_TRANSITIONS[prev_state]
                    ):
                        errors.append(
                            f"{prefix} invalid state transition {prev_state} -> {state!r} for {target_id}"
                        )
            if isinstance(op, str) and _is_hashable_str(target_id):
                pair = (op, target_id)
                if pair in seen_non_create_targets:
                    errors.append(f"{prefix} duplicate operation {op} on {target_id}")
                seen_non_create_targets.add(pair)

        owner_id = ev.get("owner_id")
        if not _is_hashable_str(owner_id):
            errors.append(f"{prefix}.owner_id must be non-empty string")
        elif participant_ids is not None and owner_id not in participant_ids:
            errors.append(f"{prefix}.owner_id unknown participant: {owner_id!r}")

        recips = ev.get("recipient_ids")
        if not isinstance(recips, list) or not all(_is_hashable_str(r) for r in recips):
            errors.append(f"{prefix}.recipient_ids must be list of non-empty strings")
        else:
            if len(recips) != len(set(recips)):
                errors.append(f"{prefix}.recipient_ids contains duplicates")
            if participant_ids is not None:
                unknown = set(recips) - participant_ids
                if unknown:
                    errors.append(f"{prefix}.recipient_ids unknown participants: {sorted(unknown)}")

        task = ev.get("task")
        if not isinstance(task, str) or not (2 <= len(task.strip()) <= 200):
            errors.append(f"{prefix}.task must be 2..200 chars")

        ctype = ev.get("commitment_type")
        ctype_valid = isinstance(ctype, str) and ctype in VALID_TYPES
        if not ctype_valid:
            errors.append(f"{prefix}.commitment_type invalid: {ctype!r}")

        if state_str is None or state_str not in VALID_STATES:
            errors.append(f"{prefix}.state invalid: {state!r}")
        elif op_valid and op in VALID_OP_STATES and state_str not in VALID_OP_STATES[op]:
            errors.append(f"{prefix}.state {state_str!r} invalid for operation {op!r}")

        conds = ev.get("conditions")
        if not isinstance(conds, list) or not all(isinstance(c, str) and c.strip() for c in conds):
            errors.append(f"{prefix}.conditions must be list of non-empty strings")
        elif op_valid and op == "CREATE" and ctype == "CONDITIONAL" and len(conds) == 0:
            errors.append(f"{prefix}.conditions cannot be empty when CREATE commitment_type=CONDITIONAL")
        elif op_valid and op == "CREATE" and ctype == "CONDITIONAL" and state_str != "CONDITIONAL":
            errors.append(f"{prefix}.state must be CONDITIONAL for CREATE with commitment_type=CONDITIONAL")

        ev_ids = ev.get("evidence_message_ids")
        if not isinstance(ev_ids, list) or len(ev_ids) == 0 or not all(_is_hashable_str(m) for m in ev_ids):
            errors.append(f"{prefix}.evidence_message_ids must be non-empty list of strings")
        else:
            if len(ev_ids) != len(set(ev_ids)):
                errors.append(f"{prefix}.evidence_message_ids contains duplicates")
            if msg_ids is not None:
                unknown = set(ev_ids) - msg_ids
                if unknown:
                    errors.append(f"{prefix}.evidence_message_ids unknown messages: {sorted(unknown)}")

        review_flag = ev.get("review_required")
        if not isinstance(review_flag, bool):
            errors.append(f"{prefix}.review_required must be boolean")

        due = ev.get("due")
        if not isinstance(due, dict):
            errors.append(f"{prefix}.due must be an object")
        else:
            dkeys = set(due.keys())
            if dkeys != DUE_REQUIRED_KEYS:
                errors.append(f"{prefix}.due keys mismatch: got {sorted(dkeys)}")
            kind = due.get("kind")
            dt = due.get("datetime")
            d = due.get("date")
            win = due.get("window")
            expr = due.get("expression")
            tz = due.get("timezone")
            kind_valid = isinstance(kind, str) and kind in VALID_DUE_KINDS
            if not kind_valid:
                errors.append(f"{prefix}.due.kind invalid: {kind!r}")
            if win is not None and (not isinstance(win, str) or win not in VALID_WINDOWS):
                errors.append(f"{prefix}.due.window invalid: {win!r}")
            if expr is not None and not isinstance(expr, str):
                errors.append(f"{prefix}.due.expression must be string or null")
            if tz is not None and not isinstance(tz, str):
                errors.append(f"{prefix}.due.timezone must be string or null")
            elif tz is not None and strict_timezone:
                tz_err = validate_timezone_name(tz)
                if tz_err is not None:
                    errors.append(f"{prefix}.due.timezone invalid: {tz_err}")
            if kind_valid and kind == "EXACT":
                if not isinstance(dt, str) or not ISO_DT_RE.match(dt):
                    errors.append(f"{prefix}.due.datetime must be ISO-8601 with offset for EXACT")
                else:
                    ok_dt, dt_flags = check_datetime_tz_consistency(dt, tz if strict_timezone else None)
                    if not ok_dt:
                        errors.append(f"{prefix}.due.datetime invalid: {dt_flags[0]} ({dt!r})")
                    elif strict_timezone and any(f.startswith("timezone_offset_mismatch") for f in dt_flags):
                        errors.append(f"{prefix}.due.datetime {dt_flags[0]}")
                if tz is None:
                    errors.append(f"{prefix}.due.timezone should be non-null for EXACT")
            elif kind_valid and kind == "DATE_ONLY":
                if dt is not None:
                    errors.append(f"{prefix}.due.datetime must be null for DATE_ONLY")
                if not isinstance(d, str) or not ISO_DATE_RE.match(d):
                    errors.append(f"{prefix}.due.date must be YYYY-MM-DD for DATE_ONLY")
                else:
                    try:
                        datetime.strptime(d, "%Y-%m-%d")
                    except ValueError:
                        errors.append(f"{prefix}.due.date invalid calendar date: {d!r}")
            elif kind_valid and kind == "TIME_WINDOW":
                if dt is not None:
                    errors.append(f"{prefix}.due.datetime must be null for TIME_WINDOW")
                if not isinstance(win, str) or win is None:
                    errors.append(f"{prefix}.due.window must be non-null for TIME_WINDOW")
                if d is not None:
                    if not isinstance(d, str) or not ISO_DATE_RE.match(d):
                        errors.append(f"{prefix}.due.date must be YYYY-MM-DD or null for TIME_WINDOW")
                    else:
                        try:
                            datetime.strptime(d, "%Y-%m-%d")
                        except ValueError:
                            errors.append(f"{prefix}.due.date invalid calendar date: {d!r}")
            elif kind_valid and kind in {"RELATIVE_EVENT", "UNSPECIFIED", "AMBIGUOUS"}:
                if dt is not None:
                    errors.append(f"{prefix}.due.datetime must be null for {kind}")
            if kind_valid and kind == "AMBIGUOUS" and review_flag is False:
                errors.append(f"{prefix}: due.kind=AMBIGUOUS requires review_required=true")

    return errors


def parse_and_validate(
    raw: str,
    input_obj: dict[str, Any] | None = None,
    *,
    strict_timezone: bool = False,
    max_bytes: int = MAX_RAW_OUTPUT_BYTES,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Combined fail-closed parse + schema/ontology validation."""
    obj, perr = parse_strict_json(raw, max_bytes=max_bytes)
    if perr is not None or obj is None:
        return None, [perr or "parse_failed"]
    errs = validate_output(obj, input_obj, strict_timezone=strict_timezone)
    return (obj, []) if not errs else (None, errs)


def _conv_fingerprint(input_obj: dict[str, Any]) -> str:
    texts = [
        f"{m.get('speaker_id','')}:{' '.join(m.get('text','').lower().split())}"
        for m in input_obj.get("messages", [])
    ]
    joined = " || ".join(texts)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()


def validate_jsonl_dataset(path: Path) -> tuple[dict[str, Any], list[str]]:
    rows = []
    errors: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                errors.append(f"{path.name}:{lineno}: bad JSONL line ({exc})")

    lang_counts = Counter()
    script_counts = Counter()
    cat_counts = Counter()
    op_counts = Counter()
    pos_count = 0
    neg_count = 0
    prompt_lens = []
    comp_lens = []
    fps = set()
    dup_count = 0
    family_ids = set()

    for i, row in enumerate(rows):
        rid = row.get("id", f"row_{i}")
        meta = row.get("metadata", {})
        inp = row.get("input")
        exp = row.get("expected_output")
        if inp is None and "prompt" in row:
            inp, pe = parse_strict_json(row["prompt"])
            if pe:
                errors.append(f"{rid}: invalid input prompt JSON: {pe}")
        if exp is None and "completion" in row:
            exp, ce = parse_strict_json(row["completion"])
            if ce:
                errors.append(f"{rid}: invalid completion JSON: {ce}")
        if not isinstance(inp, dict):
            errors.append(f"{rid}: missing/invalid input object")
            continue
        row_errs = validate_output(exp, inp)
        for e in row_errs:
            errors.append(f"{rid}: {e}")

        fp = _conv_fingerprint(inp)
        if fp in fps:
            dup_count += 1
        fps.add(fp)

        family_ids.add(meta.get("scenario_family_id", rid))
        lang_counts[meta.get("language", "unknown")] += 1
        script_counts[meta.get("script", "unknown")] += 1
        cat_counts[meta.get("category", "unknown")] += 1
        events = exp.get("events", []) if isinstance(exp, dict) else []
        if events:
            pos_count += 1
            for ev in events:
                op_counts[ev.get("operation", "unknown")] += 1
        else:
            neg_count += 1
        prompt_lens.append(len(json.dumps(inp, ensure_ascii=False)))
        comp_lens.append(len(json.dumps(exp, ensure_ascii=False)))

    n = len(rows)
    stats = {
        "file": str(path),
        "num_rows": n,
        "unique_families": len(family_ids),
        "positive_rows": pos_count,
        "negative_rows": neg_count,
        "positive_share": round(pos_count / n, 4) if n else 0.0,
        "exact_conv_duplicates": dup_count,
        "error_count": len(errors),
        "languages": dict(lang_counts.most_common()),
        "scripts": dict(script_counts.most_common()),
        "categories": dict(cat_counts.most_common()),
        "operations": dict(op_counts.most_common()),
        "avg_input_chars": round(sum(prompt_lens) / n, 1) if n else 0.0,
        "max_input_chars": max(prompt_lens, default=0),
        "avg_output_chars": round(sum(comp_lens) / n, 1) if n else 0.0,
        "max_output_chars": max(comp_lens, default=0),
        "family_ids": family_ids,
        "fingerprints": fps,
    }
    return stats, errors


def check_split_leakage(split_stats: dict[str, dict[str, Any]]) -> list[str]:
    issues: list[str] = []
    names = list(split_stats.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            fam_overlap = split_stats[a]["family_ids"] & split_stats[b]["family_ids"]
            fp_overlap = split_stats[a]["fingerprints"] & split_stats[b]["fingerprints"]
            if fam_overlap:
                issues.append(f"FAMILY LEAKAGE between {a} and {b}: {len(fam_overlap)} shared families")
            if fp_overlap:
                issues.append(f"EXACT CONV LEAKAGE between {a} and {b}: {len(fp_overlap)} shared conversations")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate PromiseLens JSONL splits")
    parser.add_argument("files", nargs="+", type=Path, help="JSONL files to validate")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    all_stats: dict[str, dict[str, Any]] = {}
    all_errors: dict[str, list[str]] = {}
    for path in args.files:
        stats, errs = validate_jsonl_dataset(path)
        all_stats[path.stem] = stats
        all_errors[path.stem] = errs

    leakage = check_split_leakage(all_stats) if len(all_stats) > 1 else []
    summary = {}
    for name, st in all_stats.items():
        clean = {k: v for k, v in st.items() if k not in {"family_ids", "fingerprints"}}
        summary[name] = clean
        print(f"=== {name} ===")
        print(json.dumps(clean, indent=2, ensure_ascii=False))
        if all_errors[name]:
            print(f"ERRORS ({len(all_errors[name])}):")
            for e in all_errors[name][:20]:
                print("  -", e)

    if leakage:
        print("=== SPLIT LEAKAGE ===")
        for item in leakage:
            print("  !", item)
    else:
        if len(all_stats) > 1:
            print("=== SPLIT LEAKAGE: NONE DETECTED ===")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps({"splits": summary, "leakage": leakage, "errors": all_errors}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    total_errs = sum(len(v) for v in all_errors.values()) + len(leakage)
    return 1 if total_errs > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
