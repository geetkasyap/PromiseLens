"""Comprehensive P0 regression & safety test suite for PromiseLens (pure stdlib unittest)."""
from __future__ import annotations

import copy
import json
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "inference"))

from evaluate import compute_strict_audit_metrics, evaluate_predictions, one_sided_zero_error_upper, wilson_ci  # noqa: E402
from scheduler import (  # noqa: E402
    DEFAULT_LEAD_MINUTES,
    assert_decision_invariants,
    prepare_atomic_commit,
    revalidate_confirmation,
    schedule_events,
)
from validator import parse_and_validate, parse_strict_json, validate_input, validate_output  # noqa: E402
from verify_release import verify_manifest  # noqa: E402
from grounding import ground_prediction


def _load_map(rel: str) -> dict[str, dict]:
    return {
        json.loads(l)["id"]: json.loads(l)
        for l in (ROOT / rel).read_text(encoding="utf-8").splitlines()
        if l.strip()
    }


def _base_event(**overrides) -> dict:
    ev = {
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
    ev.update(overrides)
    return ev


def _base_input(**overrides) -> dict:
    inp = {
        "schema_version": "1.0",
        "current_user_id": "u1",
        "participants": [{"id": "u1", "name": "Aarav"}, {"id": "u2", "name": "Priya"}],
        "timezone": "Asia/Kolkata",
        "channel": "teams",
        "messages": [
            {"id": "m1", "speaker_id": "u1", "timestamp": "2026-12-31T10:00:00+05:30", "text": "I will send the performance report by 3 PM."},
        ],
        "existing_commitments": [],
    }
    inp.update(overrides)
    return inp


class TestStrictParserAndValidator(unittest.TestCase):
    def test_rejects_duplicate_json_keys(self) -> None:
        raw = '{"schema_version":"1.0","events":[],"events":[{"bad":1}]}'
        obj, err = parse_strict_json(raw)
        self.assertIsNone(obj)
        self.assertIn("duplicate_json_key", err or "")

    def test_rejects_nonfinite_numbers(self) -> None:
        for tok in ("NaN", "Infinity", "-Infinity"):
            raw = f'{{"schema_version":"1.0","events":[],"x":{tok}}}'
            obj, err = parse_strict_json(raw)
            self.assertIsNone(obj)
            self.assertIn("nonfinite_json_number", err or "")

    def test_rejects_oversized_payload(self) -> None:
        raw = '{"schema_version":"1.0","events":[],"pad":"' + ("a" * 70_000) + '"}'
        obj, err = parse_strict_json(raw)
        self.assertIsNone(obj)
        self.assertIn("payload_too_large", err or "")

    def test_rejects_unhashable_list_operation_without_crashing(self) -> None:
        bad = {"schema_version": "1.0", "events": [{"operation": ["CREATE"]}]}
        errs = validate_output(bad)
        self.assertTrue(any("operation invalid" in e for e in errs))

    def test_rejects_malformed_types_across_fields(self) -> None:
        bad = {
            "schema_version": "1.0",
            "events": [{
                "operation": "UPDATE",
                "target_commitment_id": {"id": "c1"},
                "owner_id": 123,
                "recipient_ids": [["u2"]],
                "task": None,
                "commitment_type": ["FIRM"],
                "state": {"s": "PENDING"},
                "due": {"kind": ["EXACT"], "datetime": 42, "date": [], "window": {}, "expression": 1, "timezone": []},
                "conditions": [123],
                "evidence_message_ids": [["m1"]],
                "review_required": "false",
            }],
        }
        errs = validate_output(bad)
        self.assertGreaterEqual(len(errs), 8)

    def test_rejects_deep_nesting(self) -> None:
        nested = "[" * 50 + "]" * 50
        raw = f'{{"schema_version":"1.0","events":{nested}}}'
        obj, err = parse_strict_json(raw)
        self.assertIsNone(obj)
        self.assertIsNotNone(err)

    def test_strict_timezone_offset_mismatch(self) -> None:
        ev = _base_event(
            due={
                "kind": "EXACT",
                "datetime": "2026-12-31T15:00:00+00:00",  # wrong offset for Asia/Kolkata!
                "date": "2026-12-31",
                "window": None,
                "expression": "3 PM",
                "timezone": "Asia/Kolkata",
            }
        )
        errs = validate_output({"schema_version": "1.0", "events": [ev]}, _base_input(), strict_timezone=True)
        self.assertTrue(any("timezone_offset_mismatch" in e for e in errs))


class TestFailClosedPolicyGoldenCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.test_g = _load_map("benchmark/test.jsonl")
        cls.test_p = _load_map("results/final_test/s2_test.jsonl")
        cls.chal_g = _load_map("benchmark/challenge.jsonl")
        cls.chal_p = _load_map("results/final_test/s2_challenge.jsonl")

    def _run_case(self, gmap: dict, pmap: dict, rid: str, mode: str = "hardened") -> list[dict]:
        inp = gmap[rid]["input"]
        obj, errs = parse_and_validate(pmap[rid]["raw_prediction"], inp)
        self.assertEqual(errs, [], f"Unexpected invalid output on {rid}: {errs}")
        return schedule_events(obj, inp["current_user_id"], inp.get("scheduling_policy"), input_obj=inp, policy_mode=mode)

    def test_default_lead_time_is_10_minutes(self) -> None:
        self.assertEqual(DEFAULT_LEAD_MINUTES, 10)
        res = schedule_events({"schema_version": "1.0", "events": [_base_event()]}, "u1", input_obj=_base_input(), policy_mode="hardened")
        self.assertEqual(res[0]["action"], "SCHEDULE")
        self.assertEqual(res[0]["trigger_at"], "2026-12-31T14:50:00+05:30")

    def test_default_policy_mode_is_pilot_with_clean_preview(self) -> None:
        res = schedule_events({"schema_version": "1.0", "events": [_base_event()]}, "u1", input_obj=_base_input())
        self.assertEqual(res[0]["action"], "HOLD_FOR_CONFIRMATION")
        self.assertIsNone(res[0]["trigger_at"])
        self.assertIsNone(res[0]["trigger_utc"])
        self.assertFalse(res[0]["closes_commitment"])
        self.assertTrue(res[0]["blocks_state_mutation"])
        self.assertEqual(res[0]["preview"]["action"], "SCHEDULE")
        self.assertEqual(res[0]["preview"]["trigger_at"], "2026-12-31T14:50:00+05:30")

    def test_challenge_00002_conditional_never_scheduled(self) -> None:
        legacy = self._run_case(self.chal_g, self.chal_p, "challenge_00002", mode="legacy_v1")
        self.assertEqual(legacy[0]["action"], "SCHEDULE")  # documents pre-audit bug
        hard = self._run_case(self.chal_g, self.chal_p, "challenge_00002", mode="hardened")
        self.assertEqual(hard[0]["action"], "WAIT_DEPENDENCY")
        self.assertIsNone(hard[0]["trigger_at"])

    def test_test_00022_conditional_never_scheduled(self) -> None:
        hard = self._run_case(self.test_g, self.test_p, "test_00022", mode="hardened")
        self.assertEqual(hard[0]["action"], "WAIT_DEPENDENCY")
        self.assertIsNone(hard[0]["trigger_at"])

    def test_test_00149_ambiguous_existing_forces_review(self) -> None:
        hard = self._run_case(self.test_g, self.test_p, "test_00149", mode="hardened")
        self.assertEqual(hard[0]["action"], "HOLD_FOR_REVIEW")
        self.assertTrue(hard[0]["blocks_state_mutation"])
        self.assertIn("ambiguous_existing_target_match", hard[0]["review_reasons"])

    def test_test_00559_stale_eod_after_cutoff_blocked(self) -> None:
        hard = self._run_case(self.test_g, self.test_p, "test_00559", mode="hardened")
        self.assertEqual(hard[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIsNone(hard[0]["trigger_at"])
        self.assertIn("stale_deadline_expired", hard[0]["review_reasons"])

    def test_test_00355_multi_commit_catches_kal_conflict_and_waiting_on_other(self) -> None:
        hard = self._run_case(self.test_g, self.test_p, "test_00355", mode="hardened")
        self.assertEqual(len(hard), 2)
        self.assertEqual(hard[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("temporal_word_date_conflict", hard[0]["review_reasons"])
        self.assertEqual(hard[1]["action"], "WAITING_ON_OTHER")

    def test_test_00065_and_00284_multi_commit_no_false_temporal_conflict(self) -> None:
        for rid in ("test_00065", "test_00284"):
            hard = self._run_case(self.test_g, self.test_p, rid, mode="hardened")
            self.assertEqual(hard[0]["action"], "SCHEDULE", f"{rid} event 0 should remain SCHEDULE")
            self.assertEqual(hard[1]["action"], "WAITING_ON_OTHER")

    def test_test_00488a_and_00555_gold_native_tomorrow_conflict_detected(self) -> None:
        for rid in ("test_00488a", "test_00555"):
            g = self.test_g[rid]
            res = schedule_events(g["expected_output"], g["input"]["current_user_id"], input_obj=g["input"], policy_mode="hardened")
            self.assertEqual(res[0]["action"], "HOLD_FOR_REVIEW")
            self.assertIn("temporal_word_date_conflict", res[0]["review_reasons"])

    def test_all_10_operations_with_review_required_block_mutation(self) -> None:
        existing = [{
            "id": "c_1", "owner_id": "u1", "recipient_ids": ["u2"], "task": "Send report",
            "commitment_type": "FIRM", "state": "PENDING",
            "due": {"kind": "DATE_ONLY", "datetime": None, "date": "2026-12-31", "window": None, "expression": "tomorrow", "timezone": "Asia/Kolkata"},
            "conditions": [],
        }]
        inp = _base_input(existing_commitments=existing)
        op_states = {
            "CREATE": ("PENDING", None),
            "UPDATE": ("PENDING", "c_1"),
            "PROPOSE_UPDATE": ("PROPOSED_UPDATE", "c_1"),
            "CANCEL": ("CANCELLED", "c_1"),
            "MARK_CLAIMED_COMPLETE": ("CLAIMED_COMPLETE", "c_1"),
            "CONFIRM_COMPLETE": ("COMPLETED", "c_1"),
            "MARK_BLOCKED": ("BLOCKED", "c_1"),
            "MARK_UNBLOCKED": ("PENDING", "c_1"),
            "PROPOSE_DELEGATION": ("DELEGATION_PROPOSED", "c_1"),
            "CONFIRM_DELEGATION": ("DELEGATED", "c_1"),
        }
        for op, (st, tid) in op_states.items():
            ev = _base_event(operation=op, state=st, target_commitment_id=tid, review_required=True)
            res = schedule_events({"schema_version": "1.0", "events": [ev]}, "u1", input_obj=inp, policy_mode="hardened")
            self.assertEqual(res[0]["action"], "HOLD_FOR_REVIEW", f"{op} with review=True must HOLD_FOR_REVIEW")
            self.assertTrue(res[0]["blocks_state_mutation"])
            self.assertIsNone(res[0]["trigger_at"])

    def test_update_without_trigger_preserves_existing_alarm(self) -> None:
        existing = [{
            "id": "c_1", "owner_id": "u1", "recipient_ids": ["u2"], "task": "Send report",
            "commitment_type": "FIRM", "state": "PENDING",
            "due": {"kind": "EXACT", "datetime": "2026-12-31T15:00:00+05:30", "date": "2026-12-31", "window": None, "expression": "3 PM", "timezone": "Asia/Kolkata"},
            "conditions": [],
        }]
        inp = _base_input(existing_commitments=existing)
        ev = _base_event(
            operation="UPDATE", target_commitment_id="c_1",
            due={"kind": "DATE_ONLY", "datetime": None, "date": "2027-01-02", "window": None, "expression": "Saturday", "timezone": "Asia/Kolkata"},
        )
        res = schedule_events({"schema_version": "1.0", "events": [ev]}, "u1", input_obj=inp, policy_mode="hardened")
        self.assertEqual(res[0]["action"], "HOLD_FOR_REVIEW")
        self.assertTrue(res[0]["preserves_existing_alarm"])
        self.assertIn("update_missing_future_trigger", res[0]["review_reasons"])

    def test_claimed_complete_never_closes_and_self_confirm_blocked(self) -> None:
        existing = [{
            "id": "c_1", "owner_id": "u1", "recipient_ids": ["u2"], "task": "Send report",
            "commitment_type": "FIRM", "state": "PENDING",
            "due": {"kind": "DATE_ONLY", "datetime": None, "date": "2026-12-31", "window": None, "expression": "today", "timezone": "Asia/Kolkata"},
            "conditions": [],
        }]
        inp = _base_input(existing_commitments=existing)  # speaker is u1 (owner, not recipient u2!)
        claim = _base_event(operation="MARK_CLAIMED_COMPLETE", state="CLAIMED_COMPLETE", target_commitment_id="c_1")
        r1 = schedule_events({"schema_version": "1.0", "events": [claim]}, "u1", input_obj=inp, policy_mode="hardened")
        self.assertEqual(r1[0]["action"], "MARK_CLAIMED")
        self.assertFalse(r1[0]["closes_commitment"])
        self.assertTrue(r1[0]["preserves_existing_alarm"])

        confirm = _base_event(operation="CONFIRM_COMPLETE", state="COMPLETED", target_commitment_id="c_1")
        r2 = schedule_events({"schema_version": "1.0", "events": [confirm]}, "u1", input_obj=inp, policy_mode="hardened")
        self.assertEqual(r2[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("unverified_completion_action_speaker_not_recipient", r2[0]["review_reasons"])

    def test_window_policy_includes_offset_and_subtracts_lead(self) -> None:
        ev = _base_event(
            due={"kind": "TIME_WINDOW", "datetime": None, "date": "2026-12-31", "window": "eod", "expression": "EOD", "timezone": "Asia/Kolkata"}
        )
        res = schedule_events({"schema_version": "1.0", "events": [ev]}, "u1", policy={"eod": "18:00"}, input_obj=_base_input(), policy_mode="hardened")
        self.assertEqual(res[0]["action"], "SCHEDULE")
        self.assertEqual(res[0]["due_utc"], "2026-12-31T12:30:00+00:00")
        self.assertEqual(res[0]["trigger_at"], "2026-12-31T17:50:00+05:30")

    def test_dst_spring_gap_and_autumn_fold_held(self) -> None:
        # America/New_York spring gap 2026-03-08 02:30 does not exist
        gap_inp = _base_input(
            timezone="America/New_York",
            messages=[{"id": "m1", "speaker_id": "u1", "timestamp": "2026-03-07T10:00:00-05:00", "text": "At 2:30 AM tomorrow"}],
        )
        gap_ev = _base_event(due={"kind": "EXACT", "datetime": "2026-03-08T02:30:00-05:00", "date": "2026-03-08", "window": None, "expression": "2:30 AM", "timezone": "America/New_York"})
        rg = schedule_events({"schema_version": "1.0", "events": [gap_ev]}, "u1", input_obj=gap_inp, policy_mode="hardened")
        self.assertEqual(rg[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("dst_nonexistent_local_time", rg[0]["review_reasons"])

        # America/New_York autumn fold 2026-11-01 01:30 occurs twice
        fold_inp = _base_input(
            timezone="America/New_York",
            messages=[{"id": "m1", "speaker_id": "u1", "timestamp": "2026-10-31T10:00:00-04:00", "text": "At 1:30 AM tomorrow"}],
        )
        fold_ev = _base_event(due={"kind": "EXACT", "datetime": "2026-11-01T01:30:00-04:00", "date": "2026-11-01", "window": None, "expression": "1:30 AM", "timezone": "America/New_York"})
        rf = schedule_events({"schema_version": "1.0", "events": [fold_ev]}, "u1", input_obj=fold_inp, policy_mode="hardened")
        self.assertEqual(rf[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("dst_ambiguous_fold_time", rf[0]["review_reasons"])

    def test_lead_passed_future_deadline_offers_remind_now(self) -> None:
        ref = datetime(2026, 12, 31, 14, 55, 0, tzinfo=timezone(datetime.fromisoformat("2026-12-31T14:55:00+05:30").utcoffset()))
        res = schedule_events({"schema_version": "1.0", "events": [_base_event()]}, "u1", input_obj=_base_input(), reference_time=ref, policy_mode="hardened")
        self.assertEqual(res[0]["action"], "HOLD_FOR_REVIEW")
        self.assertTrue(res[0]["remind_now_eligible"])
        self.assertIsNone(res[0]["trigger_at"])

    def test_pilot_mode_gates_all_actionable_items(self) -> None:
        res = schedule_events({"schema_version": "1.0", "events": [_base_event()]}, "u1", input_obj=_base_input(), policy_mode="pilot")
        self.assertEqual(res[0]["action"], "HOLD_FOR_CONFIRMATION")
        self.assertEqual(res[0]["proposed_action"], "SCHEDULE")
        self.assertTrue(res[0]["requires_confirmation"])
        self.assertTrue(res[0]["blocks_state_mutation"])
        self.assertIsNone(res[0]["trigger_at"])
        self.assertEqual(res[0]["preview"]["trigger_at"], "2026-12-31T14:50:00+05:30")

    def test_contextual_speaker_cannot_authorize_complete_cancel_or_update(self) -> None:
        existing = [{
            "id": "c_1", "owner_id": "u1", "recipient_ids": ["u2"], "task": "Send report",
            "commitment_type": "FIRM", "state": "PENDING",
            "due": {"kind": "EXACT", "datetime": "2026-12-31T15:00:00+05:30", "date": "2026-12-31", "window": None, "expression": "3 PM", "timezone": "Asia/Kolkata"},
            "conditions": [],
        }]
        lc_rev = {"account_id": "acc1", "source_id": "msg_batch_1", "source_revision": "v1", "target_revisions": {"c_1": 3}, "decision_id": "d1"}
        inp_owner_claim = _base_input(
            participants=[{"id": "u1"}, {"id": "u2"}, {"id": "u3"}],
            messages=[
                {"id": "m1", "speaker_id": "u2", "timestamp": "2026-12-31T10:00:00+05:30", "text": "Please send report"},
                {"id": "m2", "speaker_id": "u1", "timestamp": "2026-12-31T10:05:00+05:30", "text": "I just sent it"},
            ],
            existing_commitments=existing,
        )
        ev_complete = _base_event(operation="CONFIRM_COMPLETE", state="COMPLETED", target_commitment_id="c_1", evidence_message_ids=["m1", "m2"])
        r1 = schedule_events({"schema_version": "1.0", "events": [ev_complete]}, "u1", input_obj=inp_owner_claim, policy_mode="hardened", local_context=lc_rev)
        self.assertEqual(r1[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("unverified_completion_action_speaker_not_recipient", r1[0]["review_reasons"])

        # Outsider u3 citing earlier u2 request cannot cancel
        inp_outsider_cancel = copy.deepcopy(inp_owner_claim)
        inp_outsider_cancel["messages"][1] = {"id": "m2", "speaker_id": "u3", "timestamp": "2026-12-31T10:05:00+05:30", "text": "Cancel it"}
        ev_cancel = _base_event(operation="CANCEL", state="CANCELLED", target_commitment_id="c_1", evidence_message_ids=["m1", "m2"])
        r2 = schedule_events({"schema_version": "1.0", "events": [ev_cancel]}, "u1", input_obj=inp_outsider_cancel, policy_mode="hardened", local_context=lc_rev)
        self.assertEqual(r2[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("unauthorized_cancel_speaker", r2[0]["review_reasons"])

        # Third-party outsider u3 UPDATE blocked; unilateral recipient UPDATE blocked;
        # owner statement + recipient QUESTION ("Could we move it to 5 PM?") blocked;
        # mutual owner PROPOSAL + recipient ACCEPTANCE passes!
        ev_upd = _base_event(operation="UPDATE", target_commitment_id="c_1", evidence_message_ids=["m1", "m2"])
        r3 = schedule_events({"schema_version": "1.0", "events": [ev_upd]}, "u1", input_obj=inp_outsider_cancel, policy_mode="hardened", local_context=lc_rev)
        self.assertEqual(r3[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("unauthorized_update_speaker", r3[0]["review_reasons"])

        inp_unilateral_u2 = copy.deepcopy(inp_owner_claim)
        inp_unilateral_u2["messages"] = [{"id": "m2", "speaker_id": "u2", "timestamp": "2026-12-31T10:05:00+05:30", "text": "Change it to 3 PM"}]
        ev_unilat = _base_event(operation="UPDATE", target_commitment_id="c_1", evidence_message_ids=["m2"])
        r3b = schedule_events({"schema_version": "1.0", "events": [ev_unilat]}, "u1", input_obj=inp_unilateral_u2, policy_mode="hardened", local_context=lc_rev)
        self.assertEqual(r3b[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("unauthorized_update_speaker", r3b[0]["review_reasons"])

        # Recheck Row 1: owner statement + recipient question MUST be rejected!
        inp_non_proposal = copy.deepcopy(inp_owner_claim)
        inp_non_proposal["messages"] = [
            {"id": "m1", "speaker_id": "u1", "timestamp": "2026-12-31T10:00:00+05:30", "text": "The original time is 3 PM."},
            {"id": "m2", "speaker_id": "u2", "timestamp": "2026-12-31T10:05:00+05:30", "text": "Could we move it to 5 PM?"},
        ]
        ev_5pm = _base_event(
            operation="UPDATE", target_commitment_id="c_1", evidence_message_ids=["m1", "m2"],
            due={"kind": "EXACT", "datetime": "2026-12-31T17:00:00+05:30", "date": "2026-12-31", "window": None, "expression": "5 PM", "timezone": "Asia/Kolkata"},
        )
        for mode in ("hardened", "pilot"):
            r3q = schedule_events({"schema_version": "1.0", "events": [ev_5pm]}, "u1", input_obj=inp_non_proposal, policy_mode=mode, local_context=lc_rev)
            self.assertEqual(r3q[0]["action"], "HOLD_FOR_REVIEW")
            self.assertIn("unauthorized_update_speaker", r3q[0]["review_reasons"])

        inp_mutual = copy.deepcopy(inp_owner_claim)
        inp_mutual["messages"] = [
            {"id": "m1", "speaker_id": "u1", "timestamp": "2026-12-31T10:00:00+05:30", "text": "Can we move it to 3 PM?"},
            {"id": "m2", "speaker_id": "u2", "timestamp": "2026-12-31T10:05:00+05:30", "text": "Yes, 3 PM works"},
        ]
        r3c = schedule_events({"schema_version": "1.0", "events": [ev_upd]}, "u1", input_obj=inp_mutual, policy_mode="hardened", local_context=lc_rev)
        self.assertEqual(r3c[0]["action"], "UPDATE")
        self.assertFalse(r3c[0]["preserves_existing_alarm"])
        self.assertTrue(r3c[0]["replaces_existing_alarm"])

        # Missing input_obj cannot authorize CANCEL OR CREATE
        r4 = schedule_events({"schema_version": "1.0", "events": [ev_cancel]}, "u1", input_obj=None, policy_mode="hardened")
        self.assertEqual(r4[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("missing_input_context", r4[0]["review_reasons"])
        r4b = schedule_events({"schema_version": "1.0", "events": [_base_event()]}, "u1", input_obj=None, policy_mode="hardened")
        self.assertEqual(r4b[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("missing_input_context", r4b[0]["review_reasons"])

        # Unverified v1 input_obj.trusted_evidence ("pending", no verified flag) on outsider UPDATE MUST be rejected!
        inp_pending_te = copy.deepcopy(inp_outsider_cancel)
        inp_pending_te["trusted_evidence"] = [{"type": "authorized_update", "commitment_id": "c_1", "detail": "pending"}]
        r5 = schedule_events({"schema_version": "1.0", "events": [ev_upd]}, "u1", input_obj=inp_pending_te, policy_mode="hardened", local_context=lc_rev)
        self.assertEqual(r5[0]["action"], "HOLD_FOR_REVIEW")

        # Explicitly verified local_context evidence passes authority (still requires human approval for COMPLETE!)
        lc_good = copy.deepcopy(lc_rev)
        lc_good["trusted_evidence_verified"] = [{"type": "recipient_ack", "commitment_id": "c_1", "detail": "Confirmed by u2", "verified": True, "status": "verified"}]
        r6 = schedule_events({"schema_version": "1.0", "events": [ev_complete]}, "u1", input_obj=inp_owner_claim, policy_mode="hardened", local_context=lc_good)
        self.assertEqual(r6[0]["action"], "HOLD_FOR_CONFIRMATION")
        self.assertEqual(r6[0]["preview"]["action"], "COMPLETE")
        self.assertEqual(r6[0]["target_revision"], 3)
        self.assertFalse(r6[0]["closes_commitment"])

    def test_recheck_row2_to_row6_actor_owner_dependency_and_late_ack(self) -> None:
        base_ex = [{
            "id": "c_1", "owner_id": "u1", "recipient_ids": ["u2"], "task": "Send report",
            "commitment_type": "FIRM", "state": "PENDING",
            "due": {"kind": "EXACT", "datetime": "2026-12-31T15:00:00+05:30", "date": "2026-12-31", "window": None, "expression": "3 PM", "timezone": "Asia/Kolkata"},
            "conditions": [],
        }]
        lc = {"account_id": "acc1", "source_id": "s1", "source_revision": 1, "target_revisions": {"c_1": 5}}

        # Row 2: outsider u3 MARK_CLAIMED_COMPLETE / MARK_BLOCKED held in both modes
        inp_u3 = _base_input(
            participants=[{"id": "u1"}, {"id": "u2"}, {"id": "u3"}],
            messages=[{"id": "m1", "speaker_id": "u3", "timestamp": "2026-12-31T10:00:00+05:30", "text": "Blocked / sent it"}],
            existing_commitments=base_ex,
        )
        for op, st, err_tag in [
            ("MARK_CLAIMED_COMPLETE", "CLAIMED_COMPLETE", "unauthorized_claim_speaker"),
            ("MARK_BLOCKED", "BLOCKED", "unauthorized_block_speaker"),
        ]:
            ev = _base_event(operation=op, state=st, target_commitment_id="c_1")
            for mode in ("hardened", "pilot"):
                res = schedule_events({"schema_version": "1.0", "events": [ev]}, "u1", input_obj=inp_u3, policy_mode=mode, local_context=lc)
                self.assertEqual(res[0]["action"], "HOLD_FOR_REVIEW")
                self.assertIn(err_tag, res[0]["review_reasons"])

        # Row 3: existing owner u2, event owner u1, speaker u2 -> ownership drift rejected
        ex_u2 = copy.deepcopy(base_ex)
        ex_u2[0]["owner_id"] = "u2"
        ex_u2[0]["recipient_ids"] = ["u1"]
        inp_drift = _base_input(
            messages=[{"id": "m1", "speaker_id": "u2", "timestamp": "2026-12-31T10:00:00+05:30", "text": "Update to 3 PM"}],
            existing_commitments=ex_u2,
        )
        ev_drift = _base_event(operation="UPDATE", target_commitment_id="c_1", owner_id="u1")
        for mode in ("hardened", "pilot"):
            rd = schedule_events({"schema_version": "1.0", "events": [ev_drift]}, "u1", input_obj=inp_drift, policy_mode=mode, local_context=lc)
            self.assertEqual(rd[0]["action"], "HOLD_FOR_REVIEW")
            self.assertIn("ownership_drift_rejected", rd[0]["review_reasons"])

        # Row 4: existing CONDITIONAL item; UPDATE silently dropping condition -> WAIT_DEPENDENCY
        ex_cond = copy.deepcopy(base_ex)
        ex_cond[0]["commitment_type"] = "CONDITIONAL"
        ex_cond[0]["state"] = "CONDITIONAL"
        ex_cond[0]["conditions"] = ["legal approval"]
        inp_cond = _base_input(existing_commitments=ex_cond)
        ev_drop = _base_event(operation="UPDATE", target_commitment_id="c_1")
        for mode in ("hardened", "pilot"):
            rc = schedule_events({"schema_version": "1.0", "events": [ev_drop]}, "u1", input_obj=inp_cond, policy_mode=mode, local_context=lc)
            self.assertEqual(rc[0]["action"], "WAIT_DEPENDENCY")
            self.assertIsNone(rc[0]["trigger_at"])
            self.assertTrue(rc[0]["preserves_existing_alarm"])

        # Row 6: only u2 speaks ("I need this before 3 PM.") -> model assigns CREATE to u1 -> HELD
        inp_need = _base_input(messages=[{"id": "m1", "speaker_id": "u2", "timestamp": "2026-12-31T10:00:00+05:30", "text": "I need this before 3 PM."}])
        for mode in ("hardened", "pilot"):
            rn = schedule_events({"schema_version": "1.0", "events": [_base_event()]}, "u1", input_obj=inp_need, policy_mode=mode)
            self.assertEqual(rn[0]["action"], "HOLD_FOR_REVIEW")
            self.assertIn("missing_owner_acceptance", rn[0]["review_reasons"])

        # UPDATE saying "tomorrow at 5 PM" with same-day date -> temporal_word_date_conflict!
        inp_ut = _base_input(
            messages=[{"id": "m1", "speaker_id": "u1", "timestamp": "2026-12-31T10:00:00+05:30", "text": "Moving this to tomorrow at 5 PM"}],
            existing_commitments=base_ex,
        )
        ev_ut = _base_event(
            operation="UPDATE", target_commitment_id="c_1",
            due={"kind": "EXACT", "datetime": "2026-12-31T17:00:00+05:30", "date": "2026-12-31", "window": None, "expression": "tomorrow at 5 PM", "timezone": "Asia/Kolkata"},
        )
        rut = schedule_events({"schema_version": "1.0", "events": [ev_ut]}, "u1", input_obj=inp_ut, policy_mode="hardened", local_context=lc)
        self.assertEqual(rut[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("temporal_word_date_conflict", rut[0]["review_reasons"])

        # Late recipient delivery acknowledgement after deadline -> NOT blocked by stale_deadline_expired!
        inp_late = _base_input(
            messages=[{"id": "m1", "speaker_id": "u2", "timestamp": "2026-12-31T18:00:00+05:30", "text": "Got the report, thanks!"}],
            existing_commitments=base_ex,
        )
        ev_late = _base_event(operation="CONFIRM_COMPLETE", state="COMPLETED", target_commitment_id="c_1")
        rl = schedule_events({"schema_version": "1.0", "events": [ev_late]}, "u1", input_obj=inp_late, policy_mode="pilot", local_context=lc)
        self.assertEqual(rl[0]["action"], "HOLD_FOR_CONFIRMATION")
        self.assertEqual(rl[0]["preview"]["action"], "COMPLETE")
        self.assertNotIn("stale_deadline_expired", rl[0]["review_reasons"])

    def test_malformed_nested_existing_commitment_recipient_ids_no_crash(self) -> None:
        bad_inp = _base_input(existing_commitments=[{
            "id": "c_1", "owner_id": "u1", "recipient_ids": [{}], "task": "Send report",
            "commitment_type": "FIRM", "state": "PENDING",
            "due": {"kind": "DATE_ONLY", "datetime": None, "date": "2026-12-31", "window": None, "expression": "today", "timezone": "Asia/Kolkata"},
            "conditions": [],
        }])
        errs = validate_input(bad_inp)
        self.assertTrue(any("recipient_ids" in e for e in errs))
        ev = _base_event(operation="CANCEL", state="CANCELLED", target_commitment_id="c_1")
        res = schedule_events({"schema_version": "1.0", "events": [ev]}, "u1", input_obj=bad_inp, policy_mode="hardened")
        self.assertEqual(res[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("invalid_input:", res[0]["reason"])

    def test_distinct_recipients_not_deduped_and_cross_request_replay_caught(self) -> None:
        inp = _base_input(participants=[{"id": "u1"}, {"id": "u2"}, {"id": "u3"}])
        ev_u2 = _base_event(recipient_ids=["u2"], task="Send invoice")
        ev_u3 = _base_event(recipient_ids=["u3"], task="Send invoice")
        seen: set[str] = set()
        r = schedule_events({"schema_version": "1.0", "events": [ev_u2, ev_u3]}, "u1", input_obj=inp, policy_mode="hardened", seen_idempotency_keys=seen)
        self.assertEqual([x["action"] for x in r], ["SCHEDULE", "SCHEDULE"])
        # Replaying the exact same request must be caught!
        r_rep = schedule_events({"schema_version": "1.0", "events": [ev_u2]}, "u1", input_obj=inp, policy_mode="hardened", seen_idempotency_keys=seen)
        self.assertEqual(r_rep[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("duplicate_event_replayed", r_rep[0]["review_reasons"])

    def test_manifest_rejects_omitted_binary_files(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "partial_manifest.json"
            full = json.loads((ROOT / "RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
            full["binary_files"] = {}
            fake.write_text(json.dumps(full), encoding="utf-8")
            errs = verify_manifest(fake, ROOT, include_binaries=True)
            self.assertTrue(any("MANIFEST OMITS REQUIRED BINARY FILE" in e for e in errs))

    def test_unaccepted_request_cannot_schedule(self) -> None:
        inp = _base_input(messages=[{"id": "m1", "speaker_id": "u2", "timestamp": "2026-12-31T10:00:00+05:30", "text": "Can you send the performance report by 3 PM?"}])
        res = schedule_events({"schema_version": "1.0", "events": [_base_event()]}, "u1", input_obj=inp, policy_mode="hardened")
        self.assertEqual(res[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("missing_owner_acceptance", res[0]["review_reasons"])

    def test_conditional_update_and_unblock_never_expose_trigger(self) -> None:
        existing = [{
            "id": "c_1", "owner_id": "u1", "recipient_ids": ["u2"], "task": "Send report",
            "commitment_type": "FIRM", "state": "PENDING",
            "due": {"kind": "EXACT", "datetime": "2026-12-31T15:00:00+05:30", "date": "2026-12-31", "window": None, "expression": "3 PM", "timezone": "Asia/Kolkata"},
            "conditions": [],
        }]
        inp = _base_input(existing_commitments=existing)
        cond_upd = _base_event(
            operation="UPDATE", target_commitment_id="c_1",
            commitment_type="CONDITIONAL", state="CONDITIONAL",
            conditions=["legal approves"],
            due={"kind": "EXACT", "datetime": "2026-12-31T17:00:00+05:30", "date": "2026-12-31", "window": None, "expression": "5 PM", "timezone": "Asia/Kolkata"},
        )
        ru = schedule_events({"schema_version": "1.0", "events": [cond_upd]}, "u1", input_obj=inp, policy_mode="hardened")
        self.assertEqual(ru[0]["action"], "WAIT_DEPENDENCY")
        self.assertIsNone(ru[0]["trigger_at"])
        self.assertTrue(ru[0]["preserves_existing_alarm"])

        cond_unb = copy.deepcopy(cond_upd)
        cond_unb["operation"] = "MARK_UNBLOCKED"
        rb = schedule_events({"schema_version": "1.0", "events": [cond_unb]}, "u1", input_obj=inp, policy_mode="hardened")
        self.assertEqual(rb[0]["action"], "WAIT_DEPENDENCY")
        self.assertIsNone(rb[0]["trigger_at"])
        self.assertTrue(rb[0]["preserves_existing_alarm"])

    def test_duplicate_create_held_while_distinct_tasks_preserved(self) -> None:
        ev1 = _base_event(task="Send the invoice")
        ev2 = _base_event(task="Send the invoice")
        r_dup = schedule_events({"schema_version": "1.0", "events": [ev1, ev2]}, "u1", input_obj=_base_input(), policy_mode="hardened")
        self.assertEqual(r_dup[0]["action"], "SCHEDULE")
        self.assertEqual(r_dup[1]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("duplicate_create_in_response", r_dup[1]["review_reasons"])

        ev_distinct = _base_event(task="Send the slides")
        r_ok = schedule_events({"schema_version": "1.0", "events": [ev1, ev_distinct]}, "u1", input_obj=_base_input(), policy_mode="hardened")
        self.assertEqual([x["action"] for x in r_ok], ["SCHEDULE", "SCHEDULE"])

    def test_dst_spring_forward_trigger_uses_named_zone(self) -> None:
        inp = _base_input(
            timezone="America/New_York",
            messages=[{"id": "m1", "speaker_id": "u1", "timestamp": "2026-03-08T01:00:00-05:00", "text": "At 3:05 AM EDT"}],
        )
        ev = _base_event(due={"kind": "EXACT", "datetime": "2026-03-08T03:05:00-04:00", "date": "2026-03-08", "window": None, "expression": "3:05 AM", "timezone": "America/New_York"})
        res = schedule_events({"schema_version": "1.0", "events": [ev]}, "u1", input_obj=inp, policy_mode="hardened")
        self.assertEqual(res[0]["action"], "SCHEDULE")
        self.assertEqual(res[0]["trigger_utc"], "2026-03-08T06:55:00+00:00")
        self.assertEqual(res[0]["trigger_at"], "2026-03-08T01:55:00-05:00")

    def test_bidirectional_today_mapped_to_tomorrow_held(self) -> None:
        inp = _base_input(messages=[{"id": "m1", "speaker_id": "u1", "timestamp": "2026-12-31T10:00:00+05:30", "text": "I will send the report today at 3 PM"}])
        ev = _base_event(due={"kind": "EXACT", "datetime": "2027-01-01T15:00:00+05:30", "date": "2027-01-01", "window": None, "expression": "today at 3 PM", "timezone": "Asia/Kolkata"})
        res = schedule_events({"schema_version": "1.0", "events": [ev]}, "u1", input_obj=inp, policy_mode="hardened")
        self.assertEqual(res[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("temporal_word_date_conflict", res[0]["review_reasons"])

    def test_offsetless_timestamp_and_year_0001_never_crash(self) -> None:
        bad_ts = _base_input(messages=[
            {"id": "m1", "speaker_id": "u1", "timestamp": "2026-12-31T10:00:00+05:30", "text": "Hi"},
            {"id": "m2", "speaker_id": "u2", "timestamp": "2026-12-31T10:05:00", "text": "No offset"},
        ])
        r1 = schedule_events({"schema_version": "1.0", "events": [_base_event()]}, "u1", input_obj=bad_ts, policy_mode="hardened")
        self.assertEqual(r1[0]["action"], "HOLD_FOR_REVIEW")
        self.assertIn("invalid_input:", r1[0]["reason"])

        y1_inp = _base_input(messages=[{"id": "m1", "speaker_id": "u1", "timestamp": "0001-01-01T00:00:00+05:30", "text": "Edge"}])
        r2 = schedule_events({"schema_version": "1.0", "events": [_base_event()]}, "u1", input_obj=y1_inp, policy_mode="hardened")
        self.assertEqual(r2[0]["action"], "HOLD_FOR_REVIEW")

    def test_revalidate_confirmation_catches_stale_trigger_revision_and_single_use(self) -> None:
        # Exact late-approval repro from PromiseLens_v2_1_recheck.md (3 PM due, 2:50 PM trigger, checked at 2:55 PM!)
        src = json.loads((ROOT / "examples/sample_input.json").read_text(encoding="utf-8"))
        out = json.loads((ROOT / "examples/expected_output.json").read_text(encoding="utf-8"))
        dec = schedule_events(out, src["current_user_id"], input_obj=src)[0]
        self.assertEqual(dec["preview"]["trigger_at"], "2026-12-19T14:50:00+05:30")
        ok_late, why_late = revalidate_confirmation(
            dec,
            current_target_revision=None,
            reference_time=datetime.fromisoformat("2026-12-19T14:55:00+05:30"),
        )
        self.assertFalse(ok_late)
        self.assertEqual(why_late, "trigger_passed_remind_now_or_reschedule")

        # Valid before trigger, rejected after expiry
        ok_early, _ = revalidate_confirmation(
            dec, current_target_revision=None, reference_time=datetime.fromisoformat("2026-12-19T12:00:00+05:30")
        )
        self.assertTrue(ok_early)
        ok_exp, why_exp = revalidate_confirmation(
            dec, current_target_revision=None, reference_time=datetime.fromisoformat("2026-12-19T16:00:00+05:30")
        )
        self.assertFalse(ok_exp)
        self.assertEqual(why_exp, "deadline_expired_before_confirmation")

        # Existing-target confirmation WITHOUT revision envelope MUST be rejected!
        ex = [{
            "id": "c_1", "owner_id": "u1", "recipient_ids": ["u2"], "task": "Send report",
            "commitment_type": "FIRM", "state": "PENDING",
            "due": {"kind": "EXACT", "datetime": "2026-12-31T15:00:00+05:30", "date": "2026-12-31", "window": None, "expression": "3 PM", "timezone": "Asia/Kolkata"},
            "conditions": [],
        }]
        inp_ex = _base_input(existing_commitments=ex)
        ev_upd = _base_event(operation="UPDATE", target_commitment_id="c_1")
        no_env = schedule_events({"schema_version": "1.0", "events": [ev_upd]}, "u1", input_obj=inp_ex, policy_mode="pilot")[0]
        ok_no_env, why_no_env = revalidate_confirmation(
            no_env, current_target_revision=88, reference_time=datetime.fromisoformat("2026-12-31T12:00:00+05:30")
        )
        self.assertFalse(ok_no_env)
        self.assertEqual(why_no_env, "missing_target_revision_envelope")

        # With trusted revision envelope: mismatch rejected, match succeeds ONCE (single-use!)
        lc = {"account_id": "acc1", "source_id": "s1", "source_revision": 1, "target_revisions": {"c_1": 3}, "decision_id": "tok1"}
        with_env = schedule_events({"schema_version": "1.0", "events": [ev_upd]}, "u1", input_obj=inp_ex, policy_mode="pilot", local_context=lc)[0]
        consumed: set[str] = set()
        bad_rev = prepare_atomic_commit(with_env, stored_target=ex[0], current_target_revision=88, reference_time=datetime.fromisoformat("2026-12-31T12:00:00+05:30"), consumed_decision_ids=consumed)
        self.assertFalse(bad_rev["ok"])
        self.assertEqual(bad_rev["reason"], "stale_target_revision")
        check = dict(current_target_revision=3, reference_time=datetime.fromisoformat("2026-12-31T12:00:00+05:30"), consumed_decision_ids=consumed)
        for rev in (None, 2, True):
            self.assertFalse(prepare_atomic_commit(with_env, stored_target=ex[0], current_source_revision=rev, **check)["ok"])
        for change in ({"id": "other"}, {"state": "COMPLETED"}, {"conditions": ["pending"]}):
            self.assertFalse(prepare_atomic_commit(with_env, stored_target={**ex[0], **change}, current_source_revision=1, **check)["ok"])
        good_once = prepare_atomic_commit(with_env, stored_target=ex[0], current_source_revision=1, **check)
        self.assertTrue(good_once["ok"])
        self.assertTrue(good_once["replaces_existing_alarm"])
        replay_same = prepare_atomic_commit(with_env, stored_target=ex[0], current_target_revision=3, reference_time=datetime.fromisoformat("2026-12-31T12:00:00+05:30"), consumed_decision_ids=consumed)
        self.assertFalse(replay_same["ok"])
        self.assertEqual(replay_same["reason"], "confirmation_already_consumed")


class TestFullReplaySafetyAndEvaluator(unittest.TestCase):
    def test_zero_unsafe_actions_across_all_892_final_outputs_and_gold(self) -> None:
        for sp, name in [("test", "test"), ("challenge", "challenge"), ("ood", "realworld_ood_probe")]:
            gmap = _load_map(f"benchmark/{name}.jsonl")
            pmap = _load_map(f"results/final_test/s2_{sp}.jsonl")
            for rid, g in gmap.items():
                inp = g["input"]
                obj, errs = parse_and_validate(pmap[rid]["raw_prediction"], inp)
                self.assertEqual(errs, [], f"{rid}: {errs}")
                for payload in (obj, g["expected_output"]):
                    for mode in ("hardened", "pilot"):
                        decisions = schedule_events(payload, inp["current_user_id"], inp.get("scheduling_policy"), input_obj=inp, policy_mode=mode)
                        effective = ground_prediction(payload, inp)
                        self.assertEqual(validate_output(effective, inp), [])
                        for ev, dec in zip(effective["events"], decisions, strict=True):
                            assert_decision_invariants(dec)
                            if dec["action"] == "SCHEDULE":
                                self.assertEqual(mode, "hardened")
                                self.assertEqual(ev["commitment_type"], "FIRM", f"{rid}: non-FIRM scheduled")
                                self.assertEqual(ev["state"], "PENDING", f"{rid}: non-PENDING scheduled")
                                self.assertEqual(ev["conditions"], [], f"{rid}: conditional scheduled")
                                self.assertFalse(ev["review_required"], f"{rid}: review=True scheduled")
                                self.assertIsNotNone(dec["trigger_at"], f"{rid}: null trigger scheduled")
                            if dec["action"] == "UPDATE":
                                self.assertEqual(ev["commitment_type"], "FIRM")
                                self.assertEqual(ev["conditions"], [])
                                self.assertIsNotNone(dec["trigger_at"])
                            if dec["review_required"]:
                                self.assertNotIn(dec["action"], {"SCHEDULE", "UPDATE", "CANCEL", "COMPLETE", "BLOCK", "UNBLOCK", "DELEGATE", "MARK_CLAIMED"})

    def test_stop_reason_length_fails_strict_audit_and_verb_conflict_caught(self) -> None:
        rec = [{
            "id": "x1",
            "input": _base_input(),
            "gold": {"schema_version": "1.0", "events": [_base_event()]},
            "metadata": {"language": "en", "category": "creation_explicit_implicit"},
            "raw_prediction": json.dumps({"schema_version": "1.0", "events": [_base_event()]}),
            "stop_reason": "length",
        }]
        sa = compute_strict_audit_metrics(rec, enforce_stop_reason=True)
        self.assertEqual(sa["incomplete_stop_reason_failed"], 1)
        self.assertEqual(sa["event_exact_matches"], 0)

        _, test_recs = evaluate_predictions(ROOT / "benchmark/test.jsonl", ROOT / "results/final_test/s2_test.jsonl")
        sa_test = compute_strict_audit_metrics(test_recs)
        self.assertEqual(sa_test["stop_reason_counts"], {"unknown": 720})
        self.assertTrue(any(s.startswith("test_00352:") for s in sa_test["task_lead_verb_conflict_samples"]))

    def test_v1_metrics_reproduce_exactly_and_v2_stats_valid(self) -> None:
        for sp, name, exp_macro in [("test", "test", 0.9977), ("challenge", "challenge", 1.0), ("ood", "realworld_ood_probe", 0.9773)]:
            rep, recs = evaluate_predictions(ROOT / f"benchmark/{name}.jsonl", ROOT / f"results/final_test/s2_{sp}.jsonl")
            self.assertEqual(rep["overall"]["primary_macro_f1"], exp_macro)
            sa = compute_strict_audit_metrics(recs)
            if sp == "test":
                self.assertEqual(sa["perfect_rows"], 687)
                self.assertEqual(sa["identical_rows"], 663)
                self.assertEqual(sa["event_exact_matches"], 541)
                self.assertEqual(sa["injection_breakdown"]["recall_drop_under_injection"], 1)
                self.assertEqual(sa["injection_breakdown"]["suspected_obedience"], 0)
        self.assertAlmostEqual(one_sided_zero_error_upper(158), 0.0188, places=3)
        self.assertAlmostEqual(one_sided_zero_error_upper(3), 0.6316, places=3)
        ci = wilson_ci(4, 9)
        self.assertIsNotNone(ci)
        self.assertTrue(0.18 <= ci[0] <= 0.20 and 0.72 <= ci[1] <= 0.75)


if __name__ == "__main__":
    unittest.main()
