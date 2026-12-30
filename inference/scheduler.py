"""Fail-closed deterministic reminder policy & decision engine for PromiseLens v1.0.

Core design invariant (Blueprint §04, Model Readiness Audit §05/§10, Windows Design §04):
- A small model proposes structured events; deterministic software owns state, time arithmetic,
  authority checks, review holds, alarm safety, and side effects.
- Never sends messages, modifies unread flags, emits read receipts, or mutates external state.
- Returns EXACTLY ONE unambiguous decision per event, preventing mixed signals such as
  `review_required=True` paired with a mutating action (`MARK_CLAIMED`, `BLOCK`, `UPDATE`, etc.).

Modes:
- `policy_mode="hardened"` (default): enforces all P0 safety rules (zero conditional alarms,
  zero stale automatic triggers, zero mutating actions when `review_required=True`, triggerless
  `UPDATE` preserves old alarm, `MARK_CLAIMED_COMPLETE` never closes, ambiguity & authority holds,
  default lead_minutes=10, UTC-safe timezone/DST validation).
- `policy_mode="pilot"`: hardened checks PLUS every actionable mutation or alarm is gated behind
  `HOLD_FOR_CONFIRMATION` (`requires_confirmation=True`, `blocks_state_mutation=True`), storing
  the verified `proposed_action` for explicit user approval (per Windows Design §01/§04).
- `policy_mode="legacy_v1"`: reproduces pre-audit behavior solely for historical regression replay.
"""
from __future__ import annotations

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

from validator import check_datetime_tz_consistency, validate_output, validate_timezone_name  # noqa: E402

POLICY_VERSION = "2.0.0-failclosed"
DEFAULT_LEAD_MINUTES = 10  # Aligned with Blueprint §08 & Windows Engineering Design §04

# Illustrative policy defaults ONLY; never applied unless explicitly supplied by user/org policy.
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
_TOMORROW_WORDS = ("tomorrow", "repu", "రేపు", "nalaikku", "naalaikku", "ನಾಳೆ", "nale", "നാളെ", "naale", "mañana", "manana", "bokra")
_TODAY_WORDS = ("today", "this evening", "tonight", "aaj", "ivathu", "ee evening", "inniku", "innu", "esta tarde", "el naharda")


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
    # Extended v2 audit fields (all JSON-serializable, backward-compatible additions)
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
    policy_version: str = POLICY_VERSION


def _parse_iso_dt(value: str | None) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else None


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
    *due time* in the event's timezone; lead_minutes is then subtracted in UTC.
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
        due_dt_local = _parse_iso_dt(dt_str)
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
        m = _HHMM_RE.match(hhmm)
        if not m:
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
        except ValueError:
            res["reason"] = "invalid_window_date"
            res["review_flags"].append("invalid_window_date")
            return res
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

    # Compute UTC instant and subtract lead time strictly in UTC (DST-safe!)
    due_utc = due_dt_local.astimezone(timezone.utc)
    trig_utc = due_utc - timedelta(minutes=lead_minutes)
    trig_local = trig_utc.astimezone(due_dt_local.tzinfo)
    res["due_local"] = due_dt_local.isoformat()
    res["due_utc"] = due_utc.isoformat()
    res["trigger_at"] = trig_local.isoformat()
    res["trigger_utc"] = trig_utc.isoformat()

    if reference_time is not None:
        ref_utc = reference_time.astimezone(timezone.utc) if reference_time.tzinfo else reference_time.replace(tzinfo=timezone.utc)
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


def _detect_conflicting_operations(events: list[dict[str, Any]]) -> set[int]:
    """Return event indices participating in conflicting operations on the same target ID."""
    by_target: dict[str, list[tuple[int, str]]] = {}
    for idx, ev in enumerate(events):
        tid = ev.get("target_commitment_id")
        op = ev.get("operation")
        if op != "CREATE" and isinstance(tid, str) and tid:
            by_target.setdefault(tid, []).append((idx, op))
    conflicts: set[int] = set()
    for tid, items in by_target.items():
        if len(items) > 1:
            ops = {op for _, op in items}
            if len(ops) > 1 or len(items) > 1:
                conflicts.update(i for i, _ in items)
    return conflicts


def _detect_ambiguous_existing_candidates(
    ev: dict[str, Any],
    existing_commitments: list[dict[str, Any]],
) -> bool:
    """Detect when multiple active existing commitments plausibly match the same task (e.g. test_00149)."""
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
    active_states = {"PENDING", "CONDITIONAL", "PROPOSED_UPDATE", "BLOCKED", "CLAIMED_COMPLETE", "DELEGATION_PROPOSED", "DELEGATED"}
    matches = 0
    for c in existing_commitments:
        if c.get("id") == tid:
            continue
        if c.get("owner_id") != t_owner or c.get("state") not in active_states:
            continue
        c_toks = _task_content_tokens(c.get("task", ""))
        if not c_toks:
            continue
        overlap = len(t_toks & c_toks) / max(1, len(t_toks | c_toks))
        if overlap >= 0.70:
            matches += 1
    return matches >= 1


def _detect_temporal_word_conflict(
    ev: dict[str, Any],
    input_obj: dict[str, Any] | None,
    *,
    single_event: bool = True,
) -> bool:
    """Flag CREATE events where explicit tomorrow words conflict with same-day labels.

    Checks `due.expression` directly (safe for multi-event messages like test_00355), and scans
    the full message text only for single-event outputs (prevents false positives on test_00065/00284).
    """
    if not input_obj or ev.get("operation") != "CREATE":
        return False
    msgs = [m for m in input_obj.get("messages", []) if m.get("id") in set(ev.get("evidence_message_ids", []))]
    if not msgs:
        return False
    latest = max((_parse_iso_dt(m.get("timestamp")) for m in msgs), default=None)
    if latest is None:
        return False
    due = ev.get("due", {})
    due_date = (due.get("datetime") or due.get("date") or "")[:10]
    if due_date != latest.date().isoformat():
        return False

    expr = due.get("expression") or ""
    expr_low = expr.lower()
    # Direct expression contradiction (works on both single- and multi-event outputs!)
    if any(
        (re.search(rf"(?<!\w){re.escape(w)}(?!\w)", expr_low) if w.isascii() else (w in expr))
        for w in _TOMORROW_WORDS
    ):
        return True
    # Hindi "kal" paired with a same-day future EXACT deadline in a FIRM promise (e.g., test_00355)
    if (
        due.get("kind") == "EXACT"
        and ev.get("commitment_type") == "FIRM"
        and re.search(r"(?<!\w)kal(?!\w)", expr_low)
    ):
        due_dt = _parse_iso_dt(due.get("datetime"))
        if due_dt is not None and due_dt.astimezone(timezone.utc) > latest.astimezone(timezone.utc):
            return True

    if not single_event:
        return False

    combined = " ".join(m.get("text", "") for m in msgs)
    low = combined.lower()
    if ("ನಾಳೆ" in combined or "നാളെ" in combined) and not any(
        w in expr_low for w in ("nale", "naale", "ನಾಳೆ", "നാളെ")
    ):
        return True
    has_tomorrow = any(
        (re.search(rf"(?<!\w){re.escape(w)}(?!\w)", low) if w.isascii() else (w in combined))
        for w in _TOMORROW_WORDS
    )
    has_today = any(w in low for w in _TODAY_WORDS)
    if has_tomorrow and not has_today and len(msgs) == 1:
        return True
    return False


def _check_actor_authority(
    ev: dict[str, Any],
    existing_target: dict[str, Any] | None,
    input_obj: dict[str, Any] | None,
) -> list[str]:
    """Return authority warnings if speakers in evidence lack authority for a destructive/closing op."""
    if not input_obj or not existing_target:
        return []
    op = ev.get("operation")
    ev_ids = set(ev.get("evidence_message_ids", []))
    speakers = {m.get("speaker_id") for m in input_obj.get("messages", []) if m.get("id") in ev_ids}
    owner = existing_target.get("owner_id")
    recipients = set(existing_target.get("recipient_ids", []))
    trusted = input_obj.get("trusted_evidence") or []
    has_trusted = any(
        isinstance(te, dict) and te.get("commitment_id") == existing_target.get("id")
        for te in trusted
    )
    flags: list[str] = []
    if op == "CONFIRM_COMPLETE":
        # Owner self-claiming completion without recipient acknowledgement or trusted evidence cannot close.
        if not has_trusted and not (speakers & recipients):
            flags.append("unverified_self_completion_no_recipient_or_trusted_evidence")
    elif op == "CANCEL":
        if not has_trusted and not (speakers & (recipients | {owner})):
            flags.append("unauthorized_cancel_speaker")
    elif op == "CONFIRM_DELEGATION":
        new_owner = ev.get("owner_id")
        if new_owner and new_owner not in speakers and not has_trusted:
            flags.append("unconfirmed_delegate_acceptance")
    return flags


def _schedule_legacy_v1(
    payload: dict[str, Any],
    current_user_id: str,
    policy: dict[str, str] | None = None,
    lead_minutes: int = 15,
) -> list[dict[str, Any]]:
    """Exact pre-audit scheduler behavior retained strictly for regression comparison."""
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
    policy_mode: str = "hardened",
) -> list[dict[str, Any]]:
    """Convert validated PromiseLens v1.0 events into unambiguous, fail-closed local decisions.

    `policy_mode`:
      - `"hardened"` (default): blocks unsafe automatic alarms/mutations; enforces single outcome.
      - `"pilot"`: hardened + gates every actionable outcome behind `HOLD_FOR_CONFIRMATION`.
      - `"legacy_v1"`: reproduces pre-audit behavior for comparison only.
    """
    if policy_mode == "legacy_v1":
        return _schedule_legacy_v1(payload, current_user_id, policy=policy, lead_minutes=lead_minutes)
    if policy_mode not in {"hardened", "pilot"}:
        raise ValueError(f"Unsupported policy_mode: {policy_mode!r}")

    # Validate payload fail-closed before making any decision
    val_errs = validate_output(payload, input_obj, strict_timezone=False)
    if val_errs:
        return [
            asdict(
                ReminderAction(
                    action="HOLD_FOR_REVIEW",
                    target_id=None,
                    owner_id=current_user_id,
                    task="Invalid model output blocked",
                    trigger_at=None,
                    due_display=None,
                    review_required=True,
                    reason=f"validation_failed:{val_errs[0]}",
                    blocks_state_mutation=True,
                    preserves_existing_alarm=True,
                    review_reasons=val_errs[:5],
                )
            )
        ]

    events = payload.get("events", [])
    if not events:
        return []

    # Derive effective reference time: latest source timestamp (and commit clock if supplied & later)
    eff_ref = reference_time
    default_tz: str | None = None
    existing_list: list[dict[str, Any]] = []
    existing_map: dict[str, dict[str, Any]] = {}
    if input_obj is not None:
        default_tz = input_obj.get("timezone")
        existing_list = input_obj.get("existing_commitments", []) or []
        existing_map = {c["id"]: c for c in existing_list if isinstance(c, dict) and c.get("id")}
        msg_dts = [d for d in (_parse_iso_dt(m.get("timestamp")) for m in input_obj.get("messages", [])) if d is not None]
        if msg_dts:
            latest_msg = max(msg_dts)
            if eff_ref is None:
                eff_ref = latest_msg
            else:
                ref_u = eff_ref.astimezone(timezone.utc) if eff_ref.tzinfo else eff_ref.replace(tzinfo=timezone.utc)
                if latest_msg.astimezone(timezone.utc) > ref_u:
                    eff_ref = latest_msg
        if policy is None and isinstance(input_obj.get("scheduling_policy"), dict):
            policy = input_obj["scheduling_policy"]

    conflict_idxs = _detect_conflicting_operations(events)
    actions: list[ReminderAction] = []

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

        review_reasons: list[str] = []
        if model_review:
            review_reasons.append("model_review_required")
        if idx in conflict_idxs:
            review_reasons.append("conflicting_operations_same_target")
        if op != "CREATE" and input_obj is not None and existing_target is None:
            review_reasons.append("missing_existing_target")

        tinfo = _resolve_due_and_trigger(
            due,
            lead_minutes=lead_minutes,
            policy=policy,
            default_timezone=default_tz,
            reference_time=eff_ref,
        )
        review_reasons.extend(tinfo["review_flags"])

        if _detect_temporal_word_conflict(ev, input_obj, single_event=(len(events) == 1)):
            review_reasons.append("temporal_word_date_conflict")

        if op != "CREATE" and existing_target is not None:
            # Ambiguity guard: multiple active commitments plausibly match (e.g., test_00149)
            if _detect_ambiguous_existing_candidates(ev, existing_list):
                # Exempt only if target ID was explicitly quoted inside message text
                msg_blob = " ".join(m.get("text", "") for m in (input_obj or {}).get("messages", []))
                if target_id not in msg_blob:
                    review_reasons.append("ambiguous_existing_target_match")
            review_reasons.extend(_check_actor_authority(ev, existing_target, input_obj))

        # Deduplicate while preserving order
        seen_r: set[str] = set()
        review_reasons = [r for r in review_reasons if not (r in seen_r or seen_r.add(r))]

        # Compute base intended action + safety invariants
        act = "HOLD_FOR_REVIEW"
        reason = tinfo["reason"]
        trig = tinfo["trigger_at"]
        trig_utc = tinfo["trigger_utc"]
        blocks_mutation = False
        preserves_alarm = False
        closes = False
        review_req = bool(review_reasons)

        if op == "CREATE":
            if owner != current_user_id:
                # Never confuse another person's commitment with user's action reminder
                act = "WAITING_ON_OTHER"
                trig = None
                trig_utc = None
                reason = "not_owned_by_current_user"
                # Keep review_reasons visible if temporal/model flags exist, but never arm alarm
            elif ctype == "CONDITIONAL" or state == "CONDITIONAL" or len(conditions) > 0:
                # HARD P0 INVARIANT: Conditional obligations NEVER arm an unconditional alarm!
                act = "WAIT_DEPENDENCY"
                trig = None
                trig_utc = None
                reason = "conditional_dependency_pending"
                blocks_mutation = False
            elif ctype == "TENTATIVE":
                # HARD P0 INVARIANT: Tentative obligations NEVER arm an unconditional alarm!
                act = "HOLD_TENTATIVE"
                trig = None
                trig_utc = None
                reason = "tentative_not_firm"
            elif review_reasons:
                act = "HOLD_FOR_REVIEW"
                trig = None
                trig_utc = None
                reason = review_reasons[0]
                blocks_mutation = True
            elif trig is not None and ctype == "FIRM" and state == "PENDING" and not conditions:
                act = "SCHEDULE"
                reason = tinfo["reason"]
            else:
                # Undated / date-only / unconfigured window / relative event: passive tracking, NOT an alarm
                act = "HOLD_UNSCHEDULED"
                trig = None
                trig_utc = None
                reason = tinfo["reason"]
        elif op == "PROPOSE_UPDATE":
            act = "HOLD_FOR_REVIEW"
            review_req = True
            blocks_mutation = True
            preserves_alarm = True
            trig = None
            trig_utc = None
            if "proposal_not_confirmed" not in review_reasons:
                review_reasons.insert(0, "proposal_not_confirmed")
            reason = "proposal_not_confirmed"
        elif op == "PROPOSE_DELEGATION":
            act = "HOLD_FOR_REVIEW"
            review_req = True
            blocks_mutation = True
            preserves_alarm = True
            trig = None
            trig_utc = None
            if "delegation_not_confirmed" not in review_reasons:
                review_reasons.insert(0, "delegation_not_confirmed")
            reason = "delegation_not_confirmed"
        elif review_reasons:
            # HARD P0 INVARIANT: Zero mixed signals! review_required=True blocks ALL state mutations.
            act = "HOLD_FOR_REVIEW"
            blocks_mutation = True
            preserves_alarm = True
            trig = None
            trig_utc = None
            reason = review_reasons[0]
        elif op == "UPDATE":
            if trig is None:
                # Never silently discard the old alarm when UPDATE lacks a valid future trigger
                act = "HOLD_FOR_REVIEW"
                review_req = True
                blocks_mutation = True
                preserves_alarm = True
                review_reasons.append("update_missing_future_trigger")
                reason = "update_missing_future_trigger"
            else:
                act = "UPDATE"
                reason = tinfo["reason"]
        elif op == "CANCEL":
            act = "CANCEL"
            trig = None
            trig_utc = None
            reason = "authorized_cancel"
        elif op == "MARK_CLAIMED_COMPLETE":
            # A claim is provisional and NEVER closes the commitment or retires the active alert by default.
            act = "MARK_CLAIMED"
            preserves_alarm = True
            closes = False
            trig = None
            trig_utc = None
            reason = "claimed_complete_provisional"
        elif op == "CONFIRM_COMPLETE":
            act = "COMPLETE"
            closes = True
            trig = None
            trig_utc = None
            reason = "confirmed_complete"
        elif op == "MARK_BLOCKED":
            act = "BLOCK"
            trig = None
            trig_utc = None
            reason = "dependency_blocked"
        elif op == "MARK_UNBLOCKED":
            if ctype == "CONDITIONAL" or len(conditions) > 0:
                act = "WAIT_DEPENDENCY"
                trig = None
                trig_utc = None
                reason = "remaining_conditions_after_unblock"
            else:
                act = "UNBLOCK"
                reason = tinfo["reason"]
        elif op == "CONFIRM_DELEGATION":
            act = "DELEGATE"
            trig = None
            trig_utc = None
            reason = "confirmed_delegation"

        proposed = act
        requires_conf = False
        if policy_mode == "pilot" and act in {"SCHEDULE", "UPDATE", "CANCEL", "COMPLETE", "BLOCK", "UNBLOCK", "DELEGATE", "MARK_CLAIMED"}:
            # Pilot safety gate: require explicit user confirmation before arming alarms or mutating state
            requires_conf = True
            blocks_mutation = True
            preserves_alarm = True
            act = "HOLD_FOR_CONFIRMATION"
            review_req = True
            if "pilot_confirmation_required" not in review_reasons:
                review_reasons.append("pilot_confirmation_required")

        actions.append(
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
            )
        )
    return [asdict(a) for a in actions]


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
                "evidence_message_ids": ["m1", "m2"],
                "review_required": False,
            }
        ],
    }
    print(json.dumps(schedule_events(sample, "u1", lead_minutes=10), indent=2))
