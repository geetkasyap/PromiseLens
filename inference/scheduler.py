"""Fail-closed deterministic reminder policy & decision engine for PromiseLens v1.0.

Policy v2.3 also grounds review suggestions in cited message text.
1. Trusted local envelope (`local_context`, outside strict v1 model input):
   - Carries `account_id`, `source_id`, `source_revision`, `target_revisions`, `decision_id`, and
     `trusted_evidence_verified` (only entries with strict `verified is True` and `status == "verified"`).
   - `input_obj["trusted_evidence"]` is NEVER treated as verified (no `verified` field in v1 schema).
2. Confirmation revalidation & atomic commit gate:
   - `revalidate_confirmation()` checks `trigger_utc <= ref_utc` (`trigger_passed_remind_now_or_reschedule`),
     `due_utc <= ref_utc`, missing preview deadlines, non-null exact `target_revision` match for existing
     targets (rejecting deleted/changed/unrevisioned targets), and single-use `consumed_decision_ids`.
   - `prepare_atomic_commit()` demonstrates reload-verify-revalidate before writing state.
3. Strict speaker, owner, state, and dependency binding:
   - Missing `input_obj` fails closed (`missing_input_context`) for ALL operations including `CREATE`.
   - `CREATE` for `current_user_id` requires positive owner acceptance (latest action turn by owner).
   - Mutual recipient `UPDATE` requires an explicit earlier owner proposal AND explicit recipient acceptance
     (blocks `"The original time is 3 PM."` + `"Could we move it to 5 PM?"`).
   - Actor checks apply to `MARK_CLAIMED_COMPLETE` and `MARK_BLOCKED` too (outsider `u3` held).
   - Ownership drift (`ev.owner_id != existing.owner_id`) rejected outside `CONFIRM_DELEGATION`.
   - Unresolved dependencies on existing `CONDITIONAL`/`BLOCKED` items are preserved unless explicitly
     resolved by verified trusted evidence in `local_context`.
   - Successful hardened `UPDATE` explicitly sets `preserves_existing_alarm=False, replaces_existing_alarm=True`.
4. Consistent clocks, nested input checks & scoped deduplication:
   - Temporal word-conflict checks run on ALL alarm-producing ops (`CREATE`, `UPDATE`, `MARK_UNBLOCKED`).
   - Late delivery acknowledgements (`CONFIRM_COMPLETE`, `MARK_CLAIMED_COMPLETE`, `CANCEL`, `MARK_BLOCKED`,
     `PROPOSE_DELEGATION`, `CONFIRM_DELEGATION`) are NOT blocked by `stale_deadline_expired`.
   - Scoped `idempotency_key` includes `account_id`, `source_id`, `source_revision`, `sorted(recipient_ids)`,
     and supports cross-request replay detection via `seen_idempotency_keys`.
   - Named-zone DST trigger conversion, overflow safety, and clean `preview` hold invariants retained.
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

if __package__:
    from .grounding import ground_prediction
else:
    from grounding import ground_prediction

POLICY_VERSION = "2.3.0-failclosed"
DEFAULT_LEAD_MINUTES = 10  # Aligned with Blueprint §08 & Windows Engineering Design §04

HOLD_ACTIONS = frozenset({
    "HOLD_FOR_REVIEW",
    "HOLD_FOR_CONFIRMATION",
    "HOLD_TENTATIVE",
    "HOLD_UNSCHEDULED",
    "WAIT_DEPENDENCY",
})

ALARM_PRODUCING_OPS = frozenset({"CREATE", "UPDATE", "MARK_UNBLOCKED"})
NON_TRANSFER_EXISTING_OPS = frozenset({
    "UPDATE",
    "PROPOSE_UPDATE",
    "CANCEL",
    "MARK_CLAIMED_COMPLETE",
    "CONFIRM_COMPLETE",
    "MARK_BLOCKED",
    "MARK_UNBLOCKED",
    "PROPOSE_DELEGATION",
})

ALLOWED_TRUSTED_EVIDENCE_TYPES: dict[str, frozenset[str]] = {
    "CONFIRM_COMPLETE": frozenset({"delivery_receipt", "recipient_ack", "system_completion", "verified_delivery"}),
    "CANCEL": frozenset({"authorized_cancel", "system_cancellation", "recipient_cancel_ack"}),
    "CONFIRM_DELEGATION": frozenset({"delegate_acceptance", "system_delegation"}),
    "UPDATE": frozenset({"authorized_update", "system_update"}),
    "MARK_UNBLOCKED": frozenset({"dependency_resolved", "approval_received", "system_unblock"}),
    "MARK_CLAIMED_COMPLETE": frozenset({"delivery_receipt", "recipient_ack", "verified_delivery"}),
    "MARK_BLOCKED": frozenset({"dependency_blocked", "system_block"}),
}
DEPENDENCY_RESOLUTION_TYPES = frozenset({"dependency_resolved", "approval_received", "system_unblock"})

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
_PROPOSAL_PATTERNS = re.compile(
    r"(\?|\b(move|shift|reschedule|postpone|extend|push|change|mathalama|tareen|maattamo|shift karein|pasamos|madona)\b)",
    re.IGNORECASE,
)
_ACCEPTANCE_PATTERNS = re.compile(
    r"\b(yes|yeah|yep|sure|ok|okay|works|agreed|let's lock|lock|fine|sounds good|confirmed|approved|haan|ha|sari|sare|sheri|sahi rahega|pakka|me viene bien)\b",
    re.IGNORECASE,
)
_QUESTION_REQUEST_PATTERNS = re.compile(
    r"(\?|\b(can we|could we|would you|can you|could you|should we|may we)\b)",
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
    replaces_existing_alarm: bool = False
    closes_commitment: bool = False
    remind_now_eligible: bool = False
    review_reasons: list[str] = field(default_factory=list)
    preview: dict[str, Any] | None = None
    action_message_id: str | None = None
    source_revision: str | int | None = None
    target_revision: int | None = None
    decision_id: str | None = None
    idempotency_key: str | None = None
    policy_version: str = POLICY_VERSION


def _parse_iso_dt_utc(value: str | None) -> tuple[datetime | None, datetime | None]:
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


def _event_idempotency_key(
    ev: dict[str, Any],
    due_utc_or_date: str | None,
    local_context: dict[str, Any] | None = None,
) -> str:
    norm_task = " ".join(re.findall(r"[a-z0-9]+", (ev.get("task") or "").lower()))
    ev_ids = ",".join(sorted(ev.get("evidence_message_ids") or []))
    recips = ",".join(sorted(ev.get("recipient_ids") or []))
    due = ev.get("due") or {}
    lc = local_context or {}
    payload = "|".join([
        str(lc.get("account_id") or ""),
        str(lc.get("source_id") or ""),
        str(lc.get("source_revision") or ""),
        str(ev.get("operation")),
        str(ev.get("owner_id")),
        recips,
        str(ev.get("target_commitment_id")),
        norm_task,
        str(due.get("kind")),
        str(due_utc_or_date or due.get("date") or due.get("window") or ""),
        ev_ids,
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _make_decision_id(idem_key: str, idx: int, local_context: dict[str, Any] | None) -> str:
    prefix = str((local_context or {}).get("decision_id") or "")
    raw = f"{prefix}|{idem_key}|{idx}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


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
        if action.get("replaces_existing_alarm"):
            raise AssertionError(f"Hold action {act} must have replaces_existing_alarm=False: {action}")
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
    elif act == "UPDATE":
        if action.get("review_required") or not action.get("trigger_at") or not action.get("trigger_utc"):
            raise AssertionError(f"UPDATE must have no review flag and valid trigger: {action}")
        if action.get("preserves_existing_alarm") or not action.get("replaces_existing_alarm"):
            raise AssertionError(f"Executable UPDATE must set replaces_existing_alarm=True and preserves_existing_alarm=False: {action}")


def revalidate_confirmation(
    decision: dict[str, Any],
    *,
    current_target_revision: int | None,
    reference_time: datetime,
    consumed_decision_ids: set[str] | None = None,
    target_exists: bool = True,
) -> tuple[bool, str]:
    """Revalidate a held `HOLD_FOR_CONFIRMATION` preview right before committing user approval.

    Enforces:
    - single-use token (if `consumed_decision_ids` is passed)
    - exact non-null target revision for ANY existing-target confirmation (never skips null!)
    - trigger freshness (`trigger_utc > ref_utc`, never approves a past trigger at 2:55 for 2:50!)
    - deadline freshness (`due_utc > ref_utc`) and non-missing preview timestamps for alarm actions.
    """
    if decision.get("action") != "HOLD_FOR_CONFIRMATION" or not isinstance(decision.get("preview"), dict):
        return False, "not_a_confirmation_preview"
    did = decision.get("decision_id")
    if not did:
        return False, "missing_decision_id"
    if consumed_decision_ids is not None and did and did in consumed_decision_ids:
        return False, "confirmation_already_consumed"

    target_id = decision.get("target_id")
    if target_id is not None:
        if not target_exists or current_target_revision is None:
            return False, "target_deleted_or_missing_revision"
        expected_rev = decision.get("target_revision")
        if expected_rev is None or isinstance(expected_rev, bool) or not isinstance(expected_rev, int):
            return False, "missing_target_revision_envelope"
        if isinstance(current_target_revision, bool) or not isinstance(current_target_revision, int):
            return False, "invalid_current_target_revision"
        if current_target_revision != expected_rev:
            return False, "stale_target_revision"

    prev = decision["preview"]
    p_act = prev.get("action")
    if p_act in {"SCHEDULE", "UPDATE", "UNBLOCK"}:
        due_utc_s = prev.get("due_utc")
        trig_utc_s = prev.get("trigger_utc")
        if not due_utc_s or not trig_utc_s:
            return False, "missing_preview_deadline"
        _, due_utc = _parse_iso_dt_utc(due_utc_s)
        _, trig_utc = _parse_iso_dt_utc(trig_utc_s)
        if due_utc is None or trig_utc is None:
            return False, "invalid_preview_deadline"
        try:
            ref_utc = reference_time.astimezone(timezone.utc) if reference_time.tzinfo else reference_time.replace(tzinfo=timezone.utc)
        except (OverflowError, ValueError):
            return False, "invalid_reference_time"
        if due_utc <= ref_utc:
            return False, "deadline_expired_before_confirmation"
        if trig_utc <= ref_utc:
            return False, "trigger_passed_remind_now_or_reschedule"
    return True, "ok_to_commit"


def prepare_atomic_commit(
    decision: dict[str, Any],
    *,
    stored_target: dict[str, Any] | None,
    current_target_revision: int | None,
    reference_time: datetime,
    consumed_decision_ids: set[str],
    current_source_revision: str | int | None = None,
    current_local_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reference atomic approval check (reload -> verify revision/owner/state/clock -> consume token)."""
    target_id = decision.get("target_id")
    if target_id is not None and stored_target is None:
        return {"ok": False, "reason": "target_deleted_or_missing", "action": "HOLD_FOR_REVIEW"}
    ok, why = revalidate_confirmation(
        decision,
        current_target_revision=current_target_revision,
        reference_time=reference_time,
        consumed_decision_ids=consumed_decision_ids,
        target_exists=(target_id is None or stored_target is not None),
    )
    if not ok:
        return {"ok": False, "reason": why, "action": "HOLD_FOR_REVIEW"}
    expected = decision.get("source_revision")
    if (type(expected) not in (int, str) or expected == "" or type(expected) is not type(current_source_revision)
            or expected != current_source_revision):
        return {"ok": False, "reason": "missing_or_stale_source_revision", "action": "HOLD_FOR_REVIEW"}
    if stored_target is not None:
        action = decision["preview"]["action"]
        if action != "DELEGATE" and stored_target.get("owner_id") != decision.get("owner_id"):
            return {"ok": False, "reason": "stored_owner_changed", "action": "HOLD_FOR_REVIEW"}
        if not target_id or stored_target.get("id") != target_id or stored_target.get("state") not in {
            "PENDING", "CONDITIONAL", "PROPOSED_UPDATE", "BLOCKED", "CLAIMED_COMPLETE", "DELEGATION_PROPOSED"
        }:
            return {"ok": False, "reason": "target_missing_changed_or_closed", "action": "HOLD_FOR_REVIEW"}
        if (action in {"UPDATE", "UNBLOCK"} and _has_existing_unresolved_dependency(stored_target)
                and not _has_verified_evidence(DEPENDENCY_RESOLUTION_TYPES, target_id, current_local_context)):
            return {"ok": False, "reason": "stored_dependency_unresolved", "action": "HOLD_FOR_REVIEW"}
    did = decision.get("decision_id")
    if did:
        consumed_decision_ids.add(did)
    prev = decision["preview"]
    return {
        "ok": True,
        "reason": "committed_single_use",
        "action": prev["action"],
        "target_id": target_id,
        "trigger_at": prev.get("trigger_at"),
        "trigger_utc": prev.get("trigger_utc"),
        "due_utc": prev.get("due_utc"),
        "closes_commitment": bool(prev.get("closes_commitment")),
        "replaces_existing_alarm": prev["action"] == "UPDATE",
    }


def resolve_trigger_time(
    due: dict[str, Any],
    lead_minutes: int = DEFAULT_LEAD_MINUTES,
    policy: dict[str, str] | None = None,
    *,
    default_timezone: str | None = None,
    reference_time: datetime | None = None,
    legacy_mode: bool = False,
) -> tuple[str | None, str]:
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
        enforce_future_alarm=True,
    )
    return info["trigger_at"], info["reason"]


def _resolve_due_and_trigger(
    due: dict[str, Any],
    *,
    lead_minutes: int,
    policy: dict[str, str] | None,
    default_timezone: str | None,
    reference_time: datetime | None,
    enforce_future_alarm: bool = True,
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

    res["due_local"] = due_dt_local.isoformat()
    res["due_utc"] = due_utc.isoformat()

    # Non-alarm ops (e.g. late recipient delivery acknowledgement) should NOT be held for alarm expiry!
    if not enforce_future_alarm:
        return res

    try:
        trig_utc = due_utc - timedelta(minutes=lead_minutes)
        target_tz = display_zi if display_zi is not None else due_dt_local.tzinfo
        trig_local = trig_utc.astimezone(target_tz)
    except (OverflowError, ValueError):
        res["reason"] = "out_of_range_trigger_datetime"
        res["review_flags"].append("out_of_range_trigger_datetime")
        return res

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


def _ordered_cited_messages(ev: dict[str, Any], input_obj: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not input_obj:
        return []
    ev_ids = set(ev.get("evidence_message_ids") or [])
    items: list[tuple[datetime, int, dict[str, Any]]] = []
    for idx, m in enumerate(input_obj.get("messages", [])):
        if m.get("id") in ev_ids:
            _, dt_utc = _parse_iso_dt_utc(m.get("timestamp"))
            if dt_utc is not None:
                items.append((dt_utc, idx, m))
    items.sort(key=lambda x: (x[0], x[1]))
    return [m for _, _, m in items]


def _has_verified_evidence(
    allowed_types: frozenset[str],
    target_id: str | None,
    local_context: dict[str, Any] | None,
) -> bool:
    """Strictly verify trusted evidence from `local_context['trusted_evidence_verified']` ONLY.

    Never trusts `input_obj['trusted_evidence']` because v1 model input schema has no verification flag.
    Requires strict boolean `verified is True` and `status == 'verified'` (defaults to rejected!).
    """
    if not local_context or not target_id or not allowed_types:
        return False
    entries = local_context.get("trusted_evidence_verified")
    if not isinstance(entries, list):
        return False
    for te in entries:
        if (
            isinstance(te, dict)
            and te.get("commitment_id") == target_id
            and te.get("type") in allowed_types
            and isinstance(te.get("detail"), str)
            and te.get("detail").strip()
            and te.get("verified") is True
            and te.get("status", "verified") == "verified"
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
    """Bidirectional temporal contradiction detector across ALL alarm-producing ops (CREATE, UPDATE, MARK_UNBLOCKED)."""
    if not input_obj or ev.get("operation") not in ALARM_PRODUCING_OPS:
        return False
    msgs = [m for m in input_obj.get("messages", []) if m.get("id") in set(ev.get("evidence_message_ids", []))]
    if not msgs:
        return False
    valid_locals = [d for d in (_parse_iso_dt_utc(m.get("timestamp"))[0] for m in msgs) if d is not None]
    if not valid_locals:
        return False
    latest_local = max(valid_locals)
    zi, _ = _resolve_zone(input_obj.get("timezone"))
    if zi is not None:
        try:
            latest_local = latest_local.astimezone(zi)
        except (OverflowError, ValueError):
            return True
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
    if day_delta != 1 and _contains_term(expr, _TOMORROW_WORDS):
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

    if day_delta >= 1 and _contains_term(expr, _TODAY_WORDS) and not _contains_term(expr, _TOMORROW_WORDS):
        return True

    if not single_event:
        return False

    combined = " ".join(m.get("text", "") for m in msgs)
    if due.get("kind") == "EXACT" and ev.get("commitment_type") == "FIRM":
        clocks = re.findall(r"(?<!\d)(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*([ap])\.?m\b", combined, re.I)
        if len(clocks) == 1:
            hour, minute, half = clocks[0]
            hh = int(hour) % 12 + (12 if half.lower() == "p" else 0)
            if due["datetime"][11:16] != f"{hh:02d}:{minute or '00'}":
                return True
    if day_delta == 0:
        if ("ನಾಳೆ" in combined or "നാളെ" in combined) and not _contains_term(expr, ("nale", "naale", "ನಾಳೆ", "നാളെ")):
            return True
        if _contains_term(combined, _TOMORROW_WORDS) and not _contains_term(combined, _TODAY_WORDS) and len(msgs) == 1:
            return True
    elif day_delta >= 1 and len(msgs) == 1:
        if _contains_term(combined, _TODAY_WORDS) and not _contains_term(combined, _TOMORROW_WORDS):
            return True
    return False


def _has_existing_unresolved_dependency(existing_target: dict[str, Any] | None) -> bool:
    if not existing_target:
        return False
    return (
        existing_target.get("commitment_type") == "CONDITIONAL"
        or existing_target.get("state") in {"CONDITIONAL", "BLOCKED"}
        or len(existing_target.get("conditions") or []) > 0
    )


def _check_actor_and_ownership(
    ev: dict[str, Any],
    existing_target: dict[str, Any] | None,
    input_obj: dict[str, Any] | None,
    cited_msgs: list[dict[str, Any]],
    current_user_id: str,
    local_context: dict[str, Any] | None,
) -> list[str]:
    op = ev.get("operation")
    if input_obj is None:
        return ["missing_input_context"]
    if not cited_msgs:
        return ["missing_action_message"]

    action_msg = cited_msgs[-1]
    prior_msgs = cited_msgs[:-1]
    action_speaker = action_msg.get("speaker_id")

    if op == "CREATE":
        owner = ev.get("owner_id")
        # Require positive owner acceptance on the action-bearing turn for current_user_id commitments!
        if owner == current_user_id and action_speaker != owner:
            return ["missing_owner_acceptance"]
        if owner == current_user_id and _QUESTION_REQUEST_PATTERNS.search(action_msg["text"]):
            return ["owner_question_needs_review"]
        return []

    if existing_target is None:
        return ["missing_existing_target"]

    # Reject ownership drift on ALL non-transfer operations
    if op in NON_TRANSFER_EXISTING_OPS and ev.get("owner_id") != existing_target.get("owner_id"):
        return ["ownership_drift_rejected"]

    owner = existing_target.get("owner_id")
    recipients = set(existing_target.get("recipient_ids") or [])
    tid = existing_target.get("id")
    has_trusted = _has_verified_evidence(ALLOWED_TRUSTED_EVIDENCE_TYPES.get(op, frozenset()), tid, local_context)

    flags: list[str] = []
    if op == "CONFIRM_COMPLETE":
        if not has_trusted and action_speaker not in recipients:
            flags.append("unverified_completion_action_speaker_not_recipient")
    elif op == "MARK_CLAIMED_COMPLETE":
        if not has_trusted and action_speaker not in (recipients | {owner}):
            flags.append("unauthorized_claim_speaker")
    elif op == "MARK_BLOCKED":
        if not has_trusted and action_speaker not in (recipients | {owner}):
            flags.append("unauthorized_block_speaker")
    elif op == "CANCEL":
        if not has_trusted and action_speaker not in (recipients | {owner}):
            flags.append("unauthorized_cancel_speaker")
    elif op == "UPDATE":
        # Owner direct update, verified trusted evidence, OR recipient EXPLICITLY accepting an earlier owner PROPOSAL!
        action_txt = (action_msg.get("text") or "").strip()
        prior_owner_proposal = any(
            m.get("speaker_id") == owner and _PROPOSAL_PATTERNS.search(m.get("text") or "")
            for m in prior_msgs
        )
        recipient_explicit_acceptance = (
            action_speaker in recipients
            and prior_owner_proposal
            and not _QUESTION_REQUEST_PATTERNS.search(action_txt)
            and not re.search(r"\b(no|not|never|don't|doesn't|nahi)\b", action_txt, re.I)
            and bool(_ACCEPTANCE_PATTERNS.search(action_txt))
        )
        if not has_trusted and action_speaker == owner and _QUESTION_REQUEST_PATTERNS.search(action_txt):
            flags.append("proposal_not_confirmed")
        elif not has_trusted and action_speaker != owner and not recipient_explicit_acceptance:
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
    if act_obj.action in HOLD_ACTIONS:
        if act_obj.action != "HOLD_FOR_CONFIRMATION":
            act_obj.trigger_at = act_obj.trigger_utc = None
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
        act_obj.replaces_existing_alarm = False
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
    local_context: dict[str, Any] | None = None,
    seen_idempotency_keys: set[str] | None = None,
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

    original = payload
    if input_obj:
        payload = ground_prediction(original, input_obj)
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
        valid_msg_utc = [d for d in (_parse_iso_dt_utc(m.get("timestamp"))[1] for m in input_obj.get("messages", [])) if d is not None]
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

    lc = local_context or {}
    target_revs = lc.get("target_revisions") if isinstance(lc.get("target_revisions"), dict) else {}
    src_rev = lc.get("source_revision")

    conflict_idxs = _detect_conflicting_operations(events)
    local_seen_keys: set[str] = set()
    results: list[dict[str, Any]] = []

    for idx, ev in enumerate(events):
        op = ev["operation"]
        owner = ev["owner_id"]
        target_id = ev.get("target_commitment_id")
        task = ev["task"]
        due = ev["due"]
        due_expr = due.get("expression")
        model_review = bool(ev["review_required"])
        existing_target = existing_map.get(target_id) if isinstance(target_id, str) else None
        raw_trev = target_revs.get(target_id) if isinstance(target_id, str) else None
        target_rev = raw_trev if (isinstance(raw_trev, int) and not isinstance(raw_trev, bool)) else None
        cited_msgs = _ordered_cited_messages(ev, input_obj)
        action_msg = cited_msgs[-1] if cited_msgs else None

        review_reasons: list[str] = []
        if idx >= len(original["events"]) or ev != original["events"][idx]:
            review_reasons.append("source_evidence_correction")
        if model_review:
            review_reasons.append("model_review_required")
        if idx in conflict_idxs:
            review_reasons.append("conflicting_operations_same_target")

        # Only alarm-producing ops check future/stale alarm triggers (late completion acks must NOT fail!)
        enforce_future = op in ALARM_PRODUCING_OPS
        tinfo = _resolve_due_and_trigger(
            due,
            lead_minutes=lead_minutes,
            policy=policy,
            default_timezone=default_tz,
            reference_time=eff_ref,
            enforce_future_alarm=enforce_future,
        )
        review_reasons.extend(tinfo["review_flags"])

        idem_key = _event_idempotency_key(ev, tinfo["due_utc"], local_context)
        did = _make_decision_id(idem_key, idx, local_context)
        if op == "CREATE":
            if idem_key in local_seen_keys:
                review_reasons.append("duplicate_create_in_response")
            elif seen_idempotency_keys is not None and idem_key in seen_idempotency_keys:
                review_reasons.append("duplicate_event_replayed")
            local_seen_keys.add(idem_key)
            if seen_idempotency_keys is not None:
                seen_idempotency_keys.add(idem_key)

        if _detect_temporal_word_conflict(ev, input_obj, single_event=(len(events) == 1)):
            review_reasons.append("temporal_word_date_conflict")

        review_reasons.extend(
            _check_actor_and_ownership(ev, existing_target, input_obj, cited_msgs, current_user_id, local_context)
        )

        # A model claim cannot clear a stored approval requirement.
        existing_dep_blocked = (
            op in {"UPDATE", "MARK_UNBLOCKED"}
            and _has_existing_unresolved_dependency(existing_target)
            and not _has_verified_evidence(DEPENDENCY_RESOLUTION_TYPES, target_id, local_context)
        )
        if existing_target and existing_target["state"] in {"COMPLETED", "CANCELLED", "DELEGATED"}:
            review_reasons.append("closed_target")

        if op != "CREATE" and existing_target is not None and _detect_ambiguous_existing_candidates(ev, existing_list):
            msg_blob = (action_msg.get("text", "") if action_msg else "")
            if target_id not in msg_blob:
                review_reasons.append("ambiguous_existing_target_match")

        seen_r: set[str] = set()
        review_reasons = [r for r in review_reasons if not (r in seen_r or seen_r.add(r))]

        act = "HOLD_FOR_REVIEW"
        reason = tinfo["reason"]
        trig = tinfo["trigger_at"]
        trig_utc = tinfo["trigger_utc"]
        blocks_mutation = False
        preserves_alarm = op != "CREATE"
        replaces_alarm = False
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
            if existing_dep_blocked:
                act = "WAIT_DEPENDENCY"
                reason = "unresolved_existing_dependency_preserved"
            else:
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
                    preserves_alarm = False
                    replaces_alarm = True
                    reason = tinfo["reason"]
        elif op == "MARK_UNBLOCKED" and existing_dep_blocked:
            act = "WAIT_DEPENDENCY"
            reason = "unresolved_existing_dependency_preserved"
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
                    replaces_existing_alarm=replaces_alarm,
                    closes_commitment=closes,
                    remind_now_eligible=tinfo["remind_now_eligible"],
                    review_reasons=review_reasons,
                    action_message_id=action_msg.get("id") if action_msg else None,
                    source_revision=src_rev,
                    target_revision=target_rev,
                    decision_id=did,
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
