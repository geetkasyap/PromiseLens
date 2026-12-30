"""Fail-closed deterministic reminder policy & decision engine for PromiseLens v1.0.

POLICY_VERSION = "2.1.0-failclosed" — closes every blocker in docs/PromiseLens_v2_followup.md:
1. Action-bearing message authority (NOT union of contextual speakers):
   - Only the latest action-bearing message in `evidence_message_ids` (or typed, provenance-checked
     `trusted_evidence`) can authorize `CONFIRM_COMPLETE`, `CANCEL`, `UPDATE`, or `CONFIRM_DELEGATION`.
   - Missing `input_obj` fails closed (`missing_input_context`) for all non-CREATE operations.
   - Closures (`CONFIRM_COMPLETE`) and transfers (`CONFIRM_DELEGATION`) + `CANCEL` require human approval
     even in `hardened` mode.
   - Unaccepted interrogative/request messages by non-owners cannot silently `SCHEDULE`.
2. Single unified alarm-eligibility rule across `CREATE`, `UPDATE`, AND `MARK_UNBLOCKED`:
   - Conditional, tentative, condition-bearing, or reviewed updates/unblocks NEVER expose an executable
     trigger and always preserve the existing alarm.
   - Duplicate identical `CREATE` events within a single response are deduplicated/held safely while
     genuinely distinct tasks remain independent.
3. Ironclad hold invariants & separated `preview`:
   - Default `policy_mode="pilot"` (matching CLI `inference/predict.py`).
   - On EVERY hold (`HOLD_FOR_REVIEW`, `HOLD_FOR_CONFIRMATION`, `HOLD_TENTATIVE`, `HOLD_UNSCHEDULED`,
     `WAIT_DEPENDENCY`), `trigger_at=None`, `trigger_utc=None`, `closes_commitment=False`,
     `blocks_state_mutation=True`, and proposed values live strictly inside `preview`.
   - `assert_decision_invariants()` and `revalidate_confirmation()` enforce contract invariants.
4. DST-safe & overflow-safe clocks:
   - Converts UTC trigger back through named IANA `ZoneInfo(tz_name)` (never fixed offset!).
   - Catches `OverflowError`/`ValueError` on year-0001/9999 dates and validates all input timestamps.
   - Detects bidirectional temporal contradictions ("tomorrow"→today AND "today"→tomorrow).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment]
    ZoneInfoNotFoundError = Exception  # type: ignore[assignment]

_EVAL_DIR = Path(__file__).resolve().parent.parent / "evaluation"
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from validator import (  # noqa: E402
    check_datetime_tz_consistency,
    validate_input,
    validate_output,
    validate_timezone_name,
)

POLICY_VERSION = "2.1.0-failclosed"
DEFAULT_LEAD_MINUTES = 10  # Aligned with Blueprint §08 & Windows Engineering Design §04

HOLD_ACTIONS = frozenset({
    "HOLD_FOR_REVIEW",
    "HOLD_FOR_CONFIRMATION",
    "HOLD_TENTATIVE",
    "HOLD_UNSCHEDULED",
    "WAIT_DEPENDENCY",
})

# Trusted evidence types permitted per lifecycle operation (untyped blobs are ignored!)
ALLOWED_TRUSTED_EVIDENCE_TYPES: dict[str, frozenset[str]] = {
    "CONFIRM_COMPLETE": frozenset({"delivery_receipt", "recipient_ack", "system_completion", "verified_delivery"}),
    "CANCEL": frozenset({"authorized_cancel", "system_cancellation", "recipient_cancel_ack"}),
    "CONFIRM_DELEGATION": frozenset({"delegate_acceptance", "system_delegation"}),
    "UPDATE": frozenset({"authorized_update", "system_update"}),
    "MARK_UNBLOCKED": frozenset({"dependency_resolved", "approval_received", "system_unblock"}),
}

# Illustrative defaults ONLY; never applied unless explicitly supplied by user/org policy.
DEFAULT_WINDOWS = {
    "morning": "09:00",
    "afternoon": "14:00",
    "evening": "18:00",
    "night": "21:00",
    "after_lunch": "14:00",
    "eod": "18:00",
    "eow": "17:00",
}

_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
_TASK_STOPWORDS = {
    "a", "an", "the", "to", "for", "of", "on", "in", "at", "by", "and", "or",
    "send", "share", "email", "forward", "submit", "deliver", "give", "update",
}
_TOMORROW_WORDS = (
    "tomorrow", "repu", "రేపు", "nalaikku", "naalaikku", "ನಾಳೆ", "nale",
    "നാളെ", "naale", "mañana", "manana", "bokra", "بكرة", "بكره",
)
_TODAY_WORDS = (
    "today", "this evening", "tonight", "aaj", "ivathu", "ee evening",
    "inniku", "innu", "esta tarde", "el naharda", "hoy", "ఈరోజు",
    "இன்று", "ഇന്ന്", "ಇವತ್ತು", "आज",
)
_REQUEST_PATTERNS = re.compile(
    r"\b(can you|could you|would you|will you|please send|please share|pls send|pls share|pampava|kalisthira|anuppuma|ayakkumo)\b",
    re.IGNORECASE,
)


@dataclass
class ReminderAction:
    action: str
    target_id: str | None
    owner_id: str
    task: str
    trigger_at: str | None
    due_display: str | None
    review_required: bool
    reason: str
    due_utc: str | None = None
    trigger_utc: str | None = None
    timezone: str | None = None
    proposed_action: str | None = None
    requires_confirmation: bool = False
    blocks_state_mutation: bool = False
    preserves_existing_alarm: bool = False
    closes_commitment: bool = False
    remind_now_eligible: bool = False
    review_reasons: list[str] = field(default_factory=list)
    preview: dict[str, Any] | None = None
    action_message_id: str | None = None
    target_revision: int | None = None
    idempotency_key: str | None = None
    policy_version: str = POLICY_VERSION


def _parse_iso_dt_utc(value: str | None) -> tuple[datetime | None, datetime | None]:
    """Return (aware_local_dt, utc_dt) or (None, None) safely (never raises OverflowError/ValueError)."""
    if not isinstance(value, str) or not value.strip():
        return None, None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None, None
    if dt.tzinfo is None:
        return None, None
    try:
        return dt, dt.astimezone(timezone.utc)
    except (OverflowError, ValueError):
        return None, None


def _task_content_tokens(task: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", re.sub(r"\(v\d+\)", "", (task or "").lower()))
    return {t for t in toks if t not in _TASK_STOPWORDS and len(t) >= 3}


def _resolve_zone(tz_name: str | None) -> tuple[Any | None, str | None]:
    if not tz_name:
        return None, "missing_timezone"
    err = validate_timezone_name(tz_name)
    if err is not None:
        return None, err
    if tz_name in {"UTC", "Z"}:
        return timezone.utc, None
    if ZoneInfo is None:
        return None, "zoneinfo_unavailable"
    try:
        return ZoneInfo(tz_name), None
    except (ZoneInfoNotFoundError, ValueError):
        return None, f"unknown_timezone:{tz_name}"


def _event_idempotency_key(ev: dict[str, Any], due_utc_or_date: str | None) -> str:
    norm_task = " ".join(re.findall(r"[a-z0-9]+", (ev.get("task") or "").lower()))
    ev_ids = ",".join(sorted(ev.get("evidence_message_ids") or []))
    due = ev.get("due") or {}
    payload = "|".join([
        str(ev.get("operation")),
        str(ev.get("owner_id")),
        str(ev.get("target_commitment_id")),
        norm_task,
        str(due.get("kind")),
        str(due_utc_or_date or due.get("date") or due.get("window") or ""),
        ev_ids,
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def assert_decision_invariants(action: dict[str, Any]) -> None:
    """Fail-fast invariant verifier for every emitted decision (enforced in CI & tests)."""
    act = action["action"]
    if act in HOLD_ACTIONS:
        if action.get("trigger_at") is not None or action.get("trigger_utc") is not None:
            raise AssertionError(f"Hold action {act} must not expose executable trigger: {action}")
        if action.get("closes_commitment"):
            raise AssertionError(f"Hold action {act} must have closes_commitment=False: {action}")
        if not action.get("blocks_state_mutation"):
            raise AssertionError(f"Hold action {act} must have blocks_state_mutation=True: {action}")
        if (action.get("target_id") is not None or act == "HOLD_FOR_CONFIRMATION") and not action.get("preserves_existing_alarm"):
            raise AssertionError(f"Hold action {act} on existing target/confirmation must preserve existing alarm: {action}")
    elif act == "WAITING_ON_OTHER":
        if action.get("trigger_at") is not None or action.get("trigger_utc") is not None:
            raise AssertionError("WAITING_ON_OTHER must not carry executable trigger")
        if action.get("closes_commitment"):
            raise AssertionError("WAITING_ON_OTHER must not close commitment")
        if action.get("review_required") and not action.get("blocks_state_mutation"):
            raise AssertionError("Reviewed WAITING_ON_OTHER must block state mutation")
    elif act == "SCHEDULE":
        if action.get("review_required") or not action.get("trigger_at") or not action.get("trigger_utc"):
            raise AssertionError(f"SCHEDULE must have no review flag and valid trigger: {action}")


def revalidate_confirmation(
    decision: dict[str, Any],
    *,
    current_target_revision: int | None,
    reference_time: datetime,
) -> tuple[bool, str]:
    """Revalidate a held `HOLD_FOR_CONFIRMATION` preview right before committing user approval."""
    if decision.get("action") != "HOLD_FOR_CONFIRMATION" or not isinstance(decision.get("preview"), dict):
        return False, "not_a_confirmation_preview"
    expected_rev = decision.get("target_revision")
    if expected_rev is not None and current_target_revision != expected_rev:
        return False, "stale_target_revision"
    prev = decision["preview"]
    due_utc_s = prev.get("due_utc")
    if prev.get("action") in {"SCHEDULE", "UPDATE", "UNBLOCK"} and due_utc_s:
        _, due_utc = _parse_iso_dt_utc(due_utc_s)
        ref_utc = reference_time.astimezone(timezone.utc) if reference_time.tzinfo else reference_time.replace(tzinfo=timezone.utc)
        if due_utc is None or due_utc <= ref_utc:
            return False, "deadline_expired_before_confirmation"
    return True, "ok_to_commit"


def resolve_trigger_time(
    due: dict[str, Any],
    lead_minutes: int = DEFAULT_LEAD_MINUTES,
    policy: dict[str, str] | None = None,
    *,
    default_timezone: str | None = None,
    reference_time: datetime | None = None,
    legacy_mode: bool = False,
) -> tuple[str | None, str]:
    """Resolve due dict into (trigger_iso, reason).

    Policy semantics (Windows Design §04): a configured TIME_WINDOW string (HH:MM) defines the
    *due time* in the event's timezone; lead_minutes is subtracted in UTC, then converted back
    through the named IANA timezone so DST spring-forward triggers never show nonexistent hours.
    """
    if legacy_mode:
        kind = due.get("kind")
        if kind == "EXACT" and due.get("datetime"):
            dt = datetime.fromisoformat(due["datetime"].replace("Z", "+00:00"))
            trig = dt - timedelta(minutes=lead_minutes)
            return trig.isoformat(), "exact_with_lead"
        if kind == "TIME_WINDOW" and due.get("date") and due.get("window"):
            if policy and policy.get(due["window"]):
                return f"{due['date']}T{policy[due['window']]}:00", "policy_window"
            return None, f"unconfigured_window:{due['window']}"
        if kind == "DATE_ONLY" and due.get("date"):
            return None, "date_only_needs_user_time"
        if kind in {"AMBIGUOUS", "RELATIVE_EVENT", "UNSPECIFIED"}:
            return None, f"non_exact:{kind.lower()}"
        return None, "missing_due"

    info = _resolve_due_and_trigger(
        due,
        lead_minutes=lead_minutes,
        policy=policy,
        default_timezone=default_timezone,
        reference_time=reference_time,
    )
    return info["trigger_at"], info["reason"]


def _resolve_due_and_trigger(
    due: dict[str, Any],
    *,
    lead_minutes: int,
    policy: dict[str, str] | None,
    default_timezone: str | None,
    reference_time: datetime | None,
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "due_local": None,
        "due_utc": None,
        "trigger_at": None,
        "trigger_utc": None,
        "timezone": due.get("timezone") or default_timezone,
        "reason": "missing_due",
        "review_flags": [],
        "remind_now_eligible": False,
        "stale_deadline": False,
        "past_trigger_future_due": False,
    }
    if lead_minutes < 0 or lead_minutes > 10_080:
        res["reason"] = "invalid_lead_minutes"
        res["review_flags"].append("invalid_lead_minutes")
        return res

    kind = due.get("kind")
    tz_name = due.get("timezone") or default_timezone
    due_dt_local: datetime | None = None
    due_utc: datetime | None = None
    display_zi: Any | None = None

    if kind == "EXACT":
        dt_str = due.get("datetime")
        if not dt_str:
            res["reason"] = "missing_exact_datetime"
            res["review_flags"].append("missing_exact_datetime")
            return res
        ok_dt, dt_flags = check_datetime_tz_consistency(dt_str, tz_name)
        if not ok_dt:
            res["reason"] = f"invalid_datetime:{dt_flags[0]}"
            res["review_flags"].extend(dt_flags)
            return res
        if dt_flags:
            res["reason"] = dt_flags[0]
            res["review_flags"].extend(dt_flags)
            return res
        due_dt_local, due_utc = _parse_iso_dt_utc(dt_str)
        if due_dt_local is None or due_utc is None:
            res["reason"] = "out_of_range_datetime"
            res["review_flags"].append("out_of_range_datetime")
            return res
        display_zi, _ = _resolve_zone(tz_name)
        res["reason"] = "exact_with_lead"
    elif kind == "TIME_WINDOW":
        win = due.get("window")
        date_str = due.get("date")
        if not win:
            res["reason"] = "missing_window"
            res["review_flags"].append("missing_window")
            return res
        if not date_str:
            res["reason"] = f"window_missing_date:{win}"
            return res
        if not (isinstance(policy, dict) and isinstance(policy.get(win), str)):
            res["reason"] = f"unconfigured_window:{win}"
            return res
        hhmm = policy[win].strip()
        if not _HHMM_RE.match(hhmm):
            res["reason"] = f"invalid_policy_time:{win}={hhmm}"
            res["review_flags"].append("invalid_policy_time")
            return res
        zi, tz_err = _resolve_zone(tz_name)
        if tz_err is not None or zi is None:
            res["reason"] = f"window_timezone_error:{tz_err}"
            res["review_flags"].append(f"window_timezone_error:{tz_err}")
            return res
        try:
            naive = datetime.strptime(f"{date_str}T{hhmm}:00", "%Y-%m-%dT%H:%M:%S")
            dt_f0 = naive.replace(tzinfo=zi, fold=0)
            dt_f1 = naive.replace(tzinfo=zi, fold=1)
            rt0 = dt_f0.astimezone(timezone.utc).astimezone(zi).replace(tzinfo=None)
            rt1 = dt_f1.astimezone(timezone.utc).astimezone(zi).replace(tzinfo=None)
            if rt0 != naive and rt1 != naive:
                res["reason"] = "dst_nonexistent_local_time"
                res["review_flags"].append("dst_nonexistent_local_time")
                return res
            if dt_f0.utcoffset() != dt_f1.utcoffset():
                res["reason"] = "dst_ambiguous_fold_time"
                res["review_flags"].append("dst_ambiguous_fold_time")
                return res
            due_dt_local = dt_f0
            due_utc = dt_f0.astimezone(timezone.utc)
            display_zi = zi
        except (OverflowError, ValueError):
            res["reason"] = "out_of_range_window_datetime"
            res["review_flags"].append("out_of_range_window_datetime")
            return res
        res["reason"] = "policy_window_due_with_lead"
    elif kind == "DATE_ONLY":
        res["reason"] = "date_only_needs_user_time" if due.get("date") else "missing_date"
        return res
    elif kind in {"AMBIGUOUS", "RELATIVE_EVENT", "UNSPECIFIED"}:
        res["reason"] = f"non_exact:{kind.lower()}"
        if kind == "AMBIGUOUS":
            res["review_flags"].append("ambiguous_deadline")
        return res
    else:
        res["reason"] = "missing_due"
        res["review_flags"].append("invalid_due_kind")
        return res

    # Subtract lead time strictly in UTC and convert back through the NAMED ZoneInfo (fixes DST spring-forward bug!)
    try:
        trig_utc = due_utc - timedelta(minutes=lead_minutes)
        target_tz = display_zi if display_zi is not None else due_dt_local.tzinfo
        trig_local = trig_utc.astimezone(target_tz)
    except (OverflowError, ValueError):
        res["reason"] = "out_of_range_trigger_datetime"
        res["review_flags"].append("out_of_range_trigger_datetime")
        return res

    res["due_local"] = due_dt_local.isoformat()
    res["due_utc"] = due_utc.isoformat()
    res["trigger_at"] = trig_local.isoformat()
    res["trigger_utc"] = trig_utc.isoformat()

    if reference_time is not None:
        try:
            ref_utc = (
                reference_time.astimezone(timezone.utc)
                if reference_time.tzinfo
                else reference_time.replace(tzinfo=timezone.utc)
            )
        except (OverflowError, ValueError):
            res["reason"] = "out_of_range_reference_time"
            res["review_flags"].append("out_of_range_reference_time")
            res["trigger_at"] = None
            res["trigger_utc"] = None
            return res
        if due_utc <= ref_utc:
            res["stale_deadline"] = True
            res["reason"] = "stale_deadline_expired"
            res["review_flags"].append("stale_deadline_expired")
            res["trigger_at"] = None
            res["trigger_utc"] = None
        elif trig_utc <= ref_utc:
            res["past_trigger_future_due"] = True
            res["remind_now_eligible"] = True
            res["reason"] = "lead_passed_future_deadline"
            res["review_flags"].append("lead_passed_future_deadline")
            res["trigger_at"] = None
            res["trigger_utc"] = None
    return res


def _action_bearing_message(ev: dict[str, Any], input_obj: dict[str, Any] | None) -> dict[str, Any] | None:
    """Select the latest cited message by (UTC timestamp, original index) as the action-bearing turn."""
    if not input_obj:
        return None
    ev_ids = set(ev.get("evidence_message_ids") or [])
    candidates: list[tuple[datetime, int, dict[str, Any]]] = []
    for idx, m in enumerate(input_obj.get("messages", [])):
        if m.get("id") in ev_ids:
            _, dt_utc = _parse_iso_dt_utc(m.get("timestamp"))
            if dt_utc is not None:
                candidates.append((dt_utc, idx, m))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]))
    return candidates[-1][2]


def _has_verified_trusted_evidence(op: str, target_id: str | None, input_obj: dict[str, Any] | None) -> bool:
    if not input_obj or not target_id:
        return False
    allowed_types = ALLOWED_TRUSTED_EVIDENCE_TYPES.get(op, frozenset())
    if not allowed_types:
        return False
    for te in input_obj.get("trusted_evidence") or []:
        if (
            isinstance(te, dict)
            and te.get("commitment_id") == target_id
            and te.get("type") in allowed_types
            and isinstance(te.get("detail"), str)
            and te.get("detail").strip()
            and te.get("verified", True) is True
        ):
            return True
    return False


def _detect_conflicting_operations(events: list[dict[str, Any]]) -> set[int]:
    by_target: dict[str, list[int]] = {}
    for idx, ev in enumerate(events):
        tid = ev.get("target_commitment_id")
        if ev.get("operation") != "CREATE" and isinstance(tid, str) and tid:
            by_target.setdefault(tid, []).append(idx)
    conflicts: set[int] = set()
    for idxs in by_target.values():
        if len(idxs) > 1:
            conflicts.update(idxs)
    return conflicts


def _detect_ambiguous_existing_candidates(ev: dict[str, Any], existing_commitments: list[dict[str, Any]]) -> bool:
    tid = ev.get("target_commitment_id")
    if not tid or len(existing_commitments) < 2:
        return False
    target = next((c for c in existing_commitments if c.get("id") == tid), None)
    if not target:
        return False
    t_toks = _task_content_tokens(target.get("task", ""))
    if not t_toks:
        return False
    t_owner = target.get("owner_id")
    active_states = {
        "PENDING", "CONDITIONAL", "PROPOSED_UPDATE", "BLOCKED",
        "CLAIMED_COMPLETE", "DELEGATION_PROPOSED", "DELEGATED",
    }
    for c in existing_commitments:
        if c.get("id") == tid or c.get("owner_id") != t_owner or c.get("state") not in active_states:
            continue
        c_toks = _task_content_tokens(c.get("task", ""))
        if not c_toks:
            continue
        if len(t_toks & c_toks) / max(1, len(t_toks | c_toks)) >= 0.70:
            return True
    return False


def _contains_term(text: str, terms: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(
        (re.search(rf"(?<!\w){re.escape(w)}(?!\w)", low) if w.isascii() else (w in text))
        for w in terms
    )


def _detect_temporal_word_conflict(
    ev: dict[str, Any],
    input_obj: dict[str, Any] | None,
    *,
    single_event: bool = True,
) -> bool:
    """Bidirectional temporal contradiction detector ('tomorrow'->today AND 'today'->tomorrow)."""
    if not input_obj or ev.get("operation") != "CREATE":
        return False
    msgs = [m for m in input_obj.get("messages", []) if m.get("id") in set(ev.get("evidence_message_ids", []))]
    if not msgs:
        return False
    local_dts = [_parse_iso_dt_utc(m.get("timestamp"))[0] for m in msgs]
    valid_locals = [d for d in local_dts if d is not None]
    if not valid_locals:
        return False
    latest_local = max(valid_locals)
    latest_date = latest_local.date()

    due = ev.get("due", {})
    due_date_s = (due.get("datetime") or due.get("date") or "")[:10]
    if not due_date_s:
        return False
    try:
        due_date = datetime.strptime(due_date_s, "%Y-%m-%d").date()
    except ValueError:
        return True
    day_delta = (due_date - latest_date).days

    expr = due.get("expression") or ""
    # Direction 1: tomorrow-word mapped to same-day (day_delta == 0)
    if day_delta == 0 and _contains_term(expr, _TOMORROW_WORDS):
        return True
    if (
        day_delta == 0
        and due.get("kind") == "EXACT"
        and ev.get("commitment_type") == "FIRM"
        and re.search(r"(?<!\w)kal(?!\w)", expr.lower())
    ):
        _, due_u = _parse_iso_dt_utc(due.get("datetime"))
        _, lat_u = _parse_iso_dt_utc(latest_local.isoformat())
        if due_u is not None and lat_u is not None and due_u > lat_u:
            return True

    # Direction 2: today-word mapped to tomorrow or later (day_delta >= 1)
    if day_delta >= 1 and _contains_term(expr, _TODAY_WORDS) and not _contains_term(expr, _TOMORROW_WORDS):
        return True

    if not single_event:
        return False

    combined = " ".join(m.get("text", "") for m in msgs)
    if day_delta == 0:
        if ("ನಾಳೆ" in combined or "നാളെ" in combined) and not _contains_term(expr, ("nale", "naale", "ನಾಳೆ", "നാളെ")):
            return True
        if _contains_term(combined, _TOMORROW_WORDS) and not _contains_term(combined, _TODAY_WORDS) and len(msgs) == 1:
            return True
    elif day_delta >= 1 and len(msgs) == 1:
        if _contains_term(combined, _TODAY_WORDS) and not _contains_term(combined, _TOMORROW_WORDS):
            return True
    return False


def _is_unaccepted_request_create(ev: dict[str, Any], action_msg: dict[str, Any] | None, input_obj: dict[str, Any] | None) -> bool:
    """Block own-task CREATE when the latest cited message is a non-owner request/question without acceptance."""
    if ev.get("operation") != "CREATE" or action_msg is None or not input_obj:
        return False
    owner = ev.get("owner_id")
    if action_msg.get("speaker_id") == owner:
        return False
    txt = (action_msg.get("text") or "").strip()
    if txt.endswith("?") or _REQUEST_PATTERNS.search(txt):
        return True
    return False


def _check_actor_authority(
    ev: dict[str, Any],
    existing_target: dict[str, Any] | None,
    input_obj: dict[str, Any] | None,
    action_msg: dict[str, Any] | None,
) -> list[str]:
    """Strictly check the ACTION-BEARING message speaker (never union of earlier context speakers!)."""
    op = ev.get("operation")
    if op == "CREATE":
        return []
    if input_obj is None:
        return ["missing_input_context"]
    if existing_target is None:
        return ["missing_existing_target"]
    if action_msg is None:
        return ["missing_action_message"]

    action_speaker = action_msg.get("speaker_id")
    owner = existing_target.get("owner_id")
    recipients = set(existing_target.get("recipient_ids") or [])
    tid = existing_target.get("id")
    has_trusted = _has_verified_trusted_evidence(op, tid, input_obj)

    flags: list[str] = []
    if op == "CONFIRM_COMPLETE":
        # Only recipient acknowledgement on the action-bearing turn OR verified trusted evidence may close.
        if not has_trusted and action_speaker not in recipients:
            flags.append("unverified_completion_action_speaker_not_recipient")
    elif op == "CANCEL":
        # Earlier contextual request from recipient CANNOT authorize outsider cancellation!
        if not has_trusted and action_speaker not in (recipients | {owner}):
            flags.append("unauthorized_cancel_speaker")
    elif op == "UPDATE":
        # Allow owner, verified trusted_evidence, OR recipient accepting an earlier owner proposal in evidence.
        # Outsider u3 OR unilateral recipient change with no prior owner turn is strictly blocked!
        ev_ids = set(ev.get("evidence_message_ids") or [])
        prior_owner_turn = any(
            m.get("id") in ev_ids and m.get("id") != action_msg.get("id") and m.get("speaker_id") == owner
            for m in input_obj.get("messages", [])
        )
        mutual_owner_recipient = action_speaker in recipients and prior_owner_turn
        if not has_trusted and action_speaker != owner and not mutual_owner_recipient:
            flags.append("unauthorized_update_speaker")
    elif op == "CONFIRM_DELEGATION":
        new_owner = ev.get("owner_id")
        if not has_trusted and action_speaker != new_owner:
            flags.append("unconfirmed_delegate_acceptance")
    elif op == "MARK_UNBLOCKED":
        if not has_trusted and action_speaker not in (recipients | {owner}):
            flags.append("unauthorized_unblock_speaker")
    return flags


def _is_alarm_eligible(
    ev: dict[str, Any],
    current_user_id: str,
    tinfo: dict[str, Any],
    review_reasons: list[str],
) -> tuple[bool, str | None]:
    """Single shared eligibility gate for ALL alarm-bearing operations (CREATE, UPDATE, MARK_UNBLOCKED)."""
    if ev.get("owner_id") != current_user_id:
        return False, "not_owned_by_current_user"
    if ev.get("commitment_type") == "CONDITIONAL" or ev.get("state") == "CONDITIONAL" or len(ev.get("conditions") or []) > 0:
        return False, "conditional_dependency_pending"
    if ev.get("commitment_type") == "TENTATIVE":
        return False, "tentative_not_firm"
    if review_reasons:
        return False, review_reasons[0]
    if ev.get("commitment_type") != "FIRM" or ev.get("state") != "PENDING":
        return False, "not_firm_pending"
    if tinfo["trigger_at"] is None or tinfo["trigger_utc"] is None:
        return False, tinfo["reason"]
    return True, None


def _finalize_action(act_obj: ReminderAction) -> dict[str, Any]:
    """Enforce ironclad decision invariants & populate separated `preview` for EVERY hold."""
    if act_obj.action in HOLD_ACTIONS:
        act_obj.preview = {
            "action": act_obj.proposed_action or act_obj.action,
            "trigger_at": act_obj.trigger_at,
            "trigger_utc": act_obj.trigger_utc,
            "due_utc": act_obj.due_utc,
            "closes_commitment": act_obj.closes_commitment,
            "target_revision": act_obj.target_revision,
        }
        act_obj.trigger_at = None
        act_obj.trigger_utc = None
        act_obj.closes_commitment = False
        act_obj.blocks_state_mutation = True
        if act_obj.target_id is not None or act_obj.action == "HOLD_FOR_CONFIRMATION":
            act_obj.preserves_existing_alarm = True
    elif act_obj.action == "WAITING_ON_OTHER":
        act_obj.trigger_at = None
        act_obj.trigger_utc = None
        act_obj.closes_commitment = False
        if act_obj.review_required:
            act_obj.blocks_state_mutation = True
    out = asdict(act_obj)
    assert_decision_invariants(out)
    return out


def _schedule_legacy_v1(
    payload: dict[str, Any],
    current_user_id: str,
    policy: dict[str, str] | None = None,
    lead_minutes: int = 15,
) -> list[dict[str, Any]]:
    actions: list[ReminderAction] = []
    for ev in payload.get("events", []):
        op = ev["operation"]
        owner = ev["owner_id"]
        if owner != current_user_id and op == "CREATE":
            actions.append(
                ReminderAction(
                    "IGNORE", ev.get("target_commitment_id"), owner, ev["task"],
                    None, ev["due"].get("expression"), False, "not_owned_by_current_user",
                    policy_version="1.0.0-legacy",
                )
            )
            continue
        trig, reason = resolve_trigger_time(ev["due"], lead_minutes=lead_minutes, policy=policy, legacy_mode=True)
        needs_review = bool(ev["review_required"]) or (op == "CREATE" and trig is None)
        if op == "CREATE":
            act = "HOLD_FOR_REVIEW" if needs_review else "SCHEDULE"
        elif op == "UPDATE":
            act = "UPDATE"
        elif op == "PROPOSE_UPDATE":
            act = "HOLD_FOR_REVIEW"
            needs_review = True
        elif op == "CANCEL":
            act = "CANCEL"
        elif op == "MARK_CLAIMED_COMPLETE":
            act = "MARK_CLAIMED"
        elif op == "CONFIRM_COMPLETE":
            act = "COMPLETE"
        elif op == "MARK_BLOCKED":
            act = "BLOCK"
        elif op == "MARK_UNBLOCKED":
            act = "UNBLOCK"
        elif op in {"PROPOSE_DELEGATION", "CONFIRM_DELEGATION"}:
            act = "HOLD_FOR_REVIEW" if op == "PROPOSE_DELEGATION" else "DELEGATE"
        else:
            act = "HOLD_FOR_REVIEW"
        actions.append(
            ReminderAction(
                act, ev.get("target_commitment_id"), owner, ev["task"],
                trig, ev["due"].get("expression"), needs_review, reason,
                policy_version="1.0.0-legacy",
            )
        )
    return [asdict(a) for a in actions]


def schedule_events(
    payload: dict[str, Any],
    current_user_id: str,
    policy: dict[str, str] | None = None,
    *,
    lead_minutes: int = DEFAULT_LEAD_MINUTES,
    input_obj: dict[str, Any] | None = None,
    reference_time: datetime | None = None,
    policy_mode: str = "pilot",
) -> list[dict[str, Any]]:
    """Convert PromiseLens v1.0 events into fail-closed local decisions (defaults to `pilot`)."""
    if policy_mode == "legacy_v1":
        return _schedule_legacy_v1(payload, current_user_id, policy=policy, lead_minutes=lead_minutes)
    if policy_mode not in {"hardened", "pilot"}:
        raise ValueError(f"Unsupported policy_mode: {policy_mode!r}")

    if input_obj is not None:
        inp_errs = validate_input(input_obj, strict_timezone=True)
        if inp_errs:
            return [
                _finalize_action(
                    ReminderAction(
                        action="HOLD_FOR_REVIEW",
                        target_id=None,
                        owner_id=current_user_id,
                        task="Invalid input payload blocked",
                        trigger_at=None,
                        due_display=None,
                        review_required=True,
                        reason=f"invalid_input:{inp_errs[0]}",
                        proposed_action="HOLD_FOR_REVIEW",
                        blocks_state_mutation=True,
                        preserves_existing_alarm=True,
                        review_reasons=inp_errs[:5],
                    )
                )
            ]

    val_errs = validate_output(payload, input_obj, strict_timezone=False)
    if val_errs:
        return [
            _finalize_action(
                ReminderAction(
                    action="HOLD_FOR_REVIEW",
                    target_id=None,
                    owner_id=current_user_id,
                    task="Invalid model output blocked",
                    trigger_at=None,
                    due_display=None,
                    review_required=True,
                    reason=f"validation_failed:{val_errs[0]}",
                    proposed_action="HOLD_FOR_REVIEW",
                    blocks_state_mutation=True,
                    preserves_existing_alarm=True,
                    review_reasons=val_errs[:5],
                )
            )
        ]

    events = payload.get("events", [])
    if not events:
        return []

    eff_ref = reference_time
    default_tz: str | None = None
    existing_list: list[dict[str, Any]] = []
    existing_map: dict[str, dict[str, Any]] = {}
    if input_obj is not None:
        default_tz = input_obj.get("timezone")
        existing_list = input_obj.get("existing_commitments", []) or []
        existing_map = {c["id"]: c for c in existing_list if isinstance(c, dict) and c.get("id")}
        msg_utc = [_parse_iso_dt_utc(m.get("timestamp"))[1] for m in input_obj.get("messages", [])]
        valid_msg_utc = [d for d in msg_utc if d is not None]
        if valid_msg_utc:
            latest_msg_utc = max(valid_msg_utc)
            if eff_ref is None:
                eff_ref = latest_msg_utc
            else:
                try:
                    ref_u = eff_ref.astimezone(timezone.utc) if eff_ref.tzinfo else eff_ref.replace(tzinfo=timezone.utc)
                    eff_ref = max(ref_u, latest_msg_utc)
                except (OverflowError, ValueError):
                    eff_ref = latest_msg_utc
        if policy is None and isinstance(input_obj.get("scheduling_policy"), dict):
            policy = input_obj["scheduling_policy"]

    conflict_idxs = _detect_conflicting_operations(events)
    seen_create_keys: set[str] = set()
    results: list[dict[str, Any]] = []

    for idx, ev in enumerate(events):
        op = ev["operation"]
        owner = ev["owner_id"]
        target_id = ev.get("target_commitment_id")
        task = ev["task"]
        ctype = ev["commitment_type"]
        state = ev["state"]
        conditions = ev.get("conditions", [])
        due = ev["due"]
        due_expr = due.get("expression")
        model_review = bool(ev["review_required"])
        existing_target = existing_map.get(target_id) if isinstance(target_id, str) else None
        target_rev = existing_target.get("revision") if existing_target else None
        action_msg = _action_bearing_message(ev, input_obj)

        review_reasons: list[str] = []
        if model_review:
            review_reasons.append("model_review_required")
        if idx in conflict_idxs:
            review_reasons.append("conflicting_operations_same_target")

        tinfo = _resolve_due_and_trigger(
            due,
            lead_minutes=lead_minutes,
            policy=policy,
            default_timezone=default_tz,
            reference_time=eff_ref,
        )
        review_reasons.extend(tinfo["review_flags"])

        idem_key = _event_idempotency_key(ev, tinfo["due_utc"])
        if op == "CREATE" and idem_key in seen_create_keys:
            review_reasons.append("duplicate_create_in_response")
        if op == "CREATE":
            seen_create_keys.add(idem_key)

        if _detect_temporal_word_conflict(ev, input_obj, single_event=(len(events) == 1)):
            review_reasons.append("temporal_word_date_conflict")

        if op == "CREATE" and _is_unaccepted_request_create(ev, action_msg, input_obj):
            review_reasons.append("possible_unaccepted_request")

        if op != "CREATE":
            review_reasons.extend(_check_actor_authority(ev, existing_target, input_obj, action_msg))
            if existing_target is not None and _detect_ambiguous_existing_candidates(ev, existing_list):
                msg_blob = (action_msg.get("text", "") if action_msg else "")
                if target_id not in msg_blob:
                    review_reasons.append("ambiguous_existing_target_match")

        # Deduplicate while preserving order
        seen_r: set[str] = set()
        review_reasons = [r for r in review_reasons if not (r in seen_r or seen_r.add(r))]

        act = "HOLD_FOR_REVIEW"
        reason = tinfo["reason"]
        trig = tinfo["trigger_at"]
        trig_utc = tinfo["trigger_utc"]
        blocks_mutation = False
        preserves_alarm = op != "CREATE"
        closes = False
        requires_conf = False
        review_req = bool(review_reasons)

        if op == "CREATE":
            eligible, block_reason = _is_alarm_eligible(ev, current_user_id, tinfo, review_reasons)
            if block_reason == "not_owned_by_current_user":
                act = "WAITING_ON_OTHER"
                trig = trig_utc = None
                reason = block_reason
            elif block_reason == "conditional_dependency_pending":
                act = "WAIT_DEPENDENCY"
                trig = trig_utc = None
                reason = block_reason
            elif block_reason == "tentative_not_firm":
                act = "HOLD_TENTATIVE"
                trig = trig_utc = None
                reason = block_reason
            elif review_reasons:
                act = "HOLD_FOR_REVIEW"
                trig = trig_utc = None
                reason = review_reasons[0]
            elif eligible:
                act = "SCHEDULE"
                reason = tinfo["reason"]
            else:
                act = "HOLD_UNSCHEDULED"
                trig = trig_utc = None
                reason = block_reason or tinfo["reason"]
        elif op == "PROPOSE_UPDATE":
            act = "HOLD_FOR_REVIEW"
            review_req = True
            if "proposal_not_confirmed" not in review_reasons:
                review_reasons.insert(0, "proposal_not_confirmed")
            reason = "proposal_not_confirmed"
        elif op == "PROPOSE_DELEGATION":
            act = "HOLD_FOR_REVIEW"
            review_req = True
            if "delegation_not_confirmed" not in review_reasons:
                review_reasons.insert(0, "delegation_not_confirmed")
            reason = "delegation_not_confirmed"
        elif review_reasons:
            act = "HOLD_FOR_REVIEW"
            reason = review_reasons[0]
        elif op == "UPDATE":
            eligible, block_reason = _is_alarm_eligible(ev, current_user_id, tinfo, review_reasons)
            if block_reason == "conditional_dependency_pending":
                act = "WAIT_DEPENDENCY"
                reason = "conditional_update_pending"
            elif block_reason == "tentative_not_firm":
                act = "HOLD_TENTATIVE"
                reason = "tentative_update_not_firm"
            elif block_reason == "not_owned_by_current_user":
                act = "WAITING_ON_OTHER"
                reason = block_reason
            elif not eligible:
                act = "HOLD_FOR_REVIEW"
                review_req = True
                review_reasons.append("update_missing_future_trigger")
                reason = "update_missing_future_trigger"
            else:
                act = "UPDATE"
                reason = tinfo["reason"]
        elif op == "MARK_UNBLOCKED":
            eligible, block_reason = _is_alarm_eligible(ev, current_user_id, tinfo, review_reasons)
            if block_reason == "conditional_dependency_pending":
                act = "WAIT_DEPENDENCY"
                reason = "remaining_conditions_after_unblock"
            elif block_reason == "tentative_not_firm":
                act = "HOLD_TENTATIVE"
                reason = "tentative_after_unblock"
            elif block_reason == "not_owned_by_current_user":
                act = "WAITING_ON_OTHER"
                reason = block_reason
            elif not eligible:
                act = "HOLD_UNSCHEDULED"
                reason = block_reason or tinfo["reason"]
            else:
                act = "UNBLOCK"
                reason = tinfo["reason"]
        elif op == "CANCEL":
            act = "CANCEL"
            trig = trig_utc = None
            reason = "authorized_cancel"
        elif op == "MARK_CLAIMED_COMPLETE":
            act = "MARK_CLAIMED"
            trig = trig_utc = None
            closes = False
            preserves_alarm = True
            reason = "claimed_complete_provisional"
        elif op == "CONFIRM_COMPLETE":
            act = "COMPLETE"
            trig = trig_utc = None
            closes = True
            reason = "confirmed_complete"
        elif op == "MARK_BLOCKED":
            act = "BLOCK"
            trig = trig_utc = None
            reason = "dependency_blocked"
        elif op == "CONFIRM_DELEGATION":
            act = "DELEGATE"
            trig = trig_utc = None
            reason = "confirmed_delegation"

        proposed = act
        # Closures, transfers, and cancellations ALWAYS require human approval (even in hardened mode)
        human_approval_ops = {"COMPLETE", "DELEGATE", "CANCEL"}
        must_confirm = (
            (policy_mode == "pilot" and act in {"SCHEDULE", "UPDATE", "CANCEL", "COMPLETE", "BLOCK", "UNBLOCK", "DELEGATE", "MARK_CLAIMED"})
            or (act in human_approval_ops)
        )
        if must_confirm:
            requires_conf = True
            review_req = True
            act = "HOLD_FOR_CONFIRMATION"
            tag = "pilot_confirmation_required" if policy_mode == "pilot" else "human_approval_required"
            if tag not in review_reasons:
                review_reasons.append(tag)

        results.append(
            _finalize_action(
                ReminderAction(
                    action=act,
                    target_id=target_id,
                    owner_id=owner,
                    task=task,
                    trigger_at=trig,
                    due_display=due_expr,
                    review_required=review_req,
                    reason=reason,
                    due_utc=tinfo["due_utc"],
                    trigger_utc=trig_utc,
                    timezone=tinfo["timezone"],
                    proposed_action=proposed,
                    requires_confirmation=requires_conf,
                    blocks_state_mutation=blocks_mutation,
                    preserves_existing_alarm=preserves_alarm,
                    closes_commitment=closes,
                    remind_now_eligible=tinfo["remind_now_eligible"],
                    review_reasons=review_reasons,
                    action_message_id=action_msg.get("id") if action_msg else None,
                    target_revision=target_rev,
                    idempotency_key=idem_key,
                )
            )
        )
    return results


def summarize_decisions(actions: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(a["action"] for a in actions)
    return {
        "total": len(actions),
        "by_action": dict(counts.most_common()),
        "scheduled_alarms": counts.get("SCHEDULE", 0),
        "blocked_mutations": sum(1 for a in actions if a.get("blocks_state_mutation")),
    }


if __name__ == "__main__":
    sample = {
        "schema_version": "1.0",
        "events": [
            {
                "operation": "CREATE",
                "target_commitment_id": None,
                "owner_id": "u1",
                "recipient_ids": ["u2"],
                "task": "Send the performance report",
                "commitment_type": "FIRM",
                "state": "PENDING",
                "due": {
                    "kind": "EXACT",
                    "datetime": "2026-12-31T15:00:00+05:30",
                    "date": "2026-12-31",
                    "window": None,
                    "expression": "3 PM",
                    "timezone": "Asia/Kolkata",
                },
                "conditions": [],
                "evidence_message_ids": ["m1"],
                "review_required": False,
            }
        ],
    }
    print(json.dumps(schedule_events(sample, "u1", lead_minutes=10, policy_mode="pilot"), indent=2))
