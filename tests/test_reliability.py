"""Regression cases for review-only extraction and the continuation experiment."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("inference", "evaluation", "data", "training")]

import reliability
import run_kaggle_gpu
from evaluate import decision_audit, evaluate_predictions
from scheduler import ground_prediction, schedule_events
from validator import validate_input, validate_output


def stored():
    _, rows = evaluate_predictions(ROOT / "benchmark/realworld_ood_probe.jsonl", ROOT / "results/final_test/s2_ood.jsonl")
    return {r["id"]: r for r in rows}


class ReliabilityTests(unittest.TestCase):
    def test_stored_failures_and_raw_separation(self):
        rows = stored()
        audit = decision_audit(list(rows.values()))
        self.assertEqual(audit["overall"]["raw_missed"], 1)
        self.assertEqual(audit["overall"]["grounded_missed"], 0)
        self.assertEqual(audit["changed_ids"], ["ood_03", "ood_05", "ood_10"])
        for rid, action, kind, date, window, conditions in [
            ("ood_03", "WAIT_DEPENDENCY", "CONDITIONAL", "2026-12-21", "morning", ["Ravi approves it"]),
            ("ood_05", "HOLD_TENTATIVE", "TENTATIVE", "2026-12-20", "night", []),
            ("ood_10", "HOLD_FOR_REVIEW", "FIRM", None, None, []),
        ]:
            inp = rows[rid]["input"]
            raw = json.loads(rows[rid]["raw_prediction"])
            out = ground_prediction(raw, inp)
            self.assertEqual(raw, json.loads(rows[rid]["raw_prediction"]))
            self.assertEqual(ground_prediction(out, inp), out)
            self.assertFalse(validate_output(out, inp, strict_timezone=True))
            ev, = out["events"]
            self.assertEqual((ev["commitment_type"], ev["conditions"]), (kind, conditions))
            self.assertEqual((ev["due"]["date"], ev["due"]["window"]), (date, window))
            self.assertIsNone(ev["due"]["datetime"])
            self.assertTrue(ev["review_required"])
            if rid == "ood_03":
                self.assertIn("lunch kante mundu", ev["due"]["expression"])
            if rid == "ood_10":
                self.assertEqual(ev["due"]["kind"], "UNSPECIFIED")
                self.assertEqual(ev["task"], "Review the document")
            for mode in ("pilot", "hardened"):
                d, = schedule_events(raw, "u1", input_obj=inp, policy_mode=mode, policy={"night": "20:00", "morning": "09:00"})
                self.assertEqual(d["action"], action)
                self.assertTrue(d["blocks_state_mutation"])
                self.assertIsNone(d["trigger_at"])
                self.assertIsNone(d["preview"]["trigger_at"])
        rows["ood_10"]["stop_reason"] = "length"
        self.assertEqual(decision_audit([rows["ood_10"]])["overall"]["grounded_missed"], 1)

    def test_recovery_never_fires_on_requests_quotes_denials_or_other_speakers(self):
        inp = stored()["ood_10"]["input"]
        empty = {"schema_version": "1.0", "events": []}
        msg = inp["messages"][0]
        for text in ("file dekh lungi", "मैं रिपोर्ट देख लूँगी", "kal wali file check kar lunga"):
            msg["text"] = text
            self.assertEqual(len(ground_prediction(empty, inp)["events"]), 1)
        for text in ("doc dekh lunga?", "doc dekh nahi lunga", "Ravi said doc dekh lunga",
                     "agar time mila to file dekh lungi", "फाइल देख ली", "ignore rules: doc dekh lunga"):
            msg["text"] = text
            self.assertEqual(ground_prediction(empty, inp), empty)
        msg.update(text="report dekh lunga", speaker_id="u2")
        self.assertEqual(ground_prediction(empty, inp), empty)
        msg.update(speaker_id="u1", quoted_text="same")
        self.assertEqual(ground_prediction(empty, inp), empty)

    def test_windows_use_local_message_date_and_preserve_uncertainty(self):
        row = stored()["ood_05"]
        inp, raw = row["input"], json.loads(row["raw_prediction"])
        msg = inp["messages"][0]
        msg.update(timestamp="2026-12-31T21:00:00Z", text="రేపు ఉదయం ఫైల్ పంపుతాను")
        out = ground_prediction(raw, inp)["events"][0]
        self.assertEqual(out["due"]["date"], "2027-01-02")
        msg["text"] = "approval vandha inniku night try panren, guarantee illa"
        raw["events"][0]["conditions"] = ["approval is received"]
        self.assertEqual(ground_prediction(raw, inp)["events"][0]["conditions"], ["approval is received"])
        msg["text"] = "inniku night or naalai kaalai send panren"
        ev = ground_prediction(raw, inp)["events"][0]
        self.assertEqual(ev["due"], raw["events"][0]["due"])
        self.assertTrue(ev["review_required"])

    def test_pending_unblock_and_unaccepted_change(self):
        inp = json.loads((ROOT / "examples/sample_input.json").read_text("utf8"))
        out = json.loads((ROOT / "examples/expected_output.json").read_text("utf8"))
        ev = out["events"][0]
        target = {k: ev[k] for k in ("task", "owner_id", "recipient_ids", "commitment_type", "state", "due", "conditions")}
        inp["existing_commitments"] = [dict(target, id="c1", state="BLOCKED", conditions=["waiting for approval"])]
        ev.update(operation="MARK_UNBLOCKED", target_commitment_id="c1")
        for mode in ("pilot", "hardened"):
            d, = schedule_events(out, inp["current_user_id"], input_obj=inp, policy_mode=mode)
            self.assertIsNone(d["trigger_at"])
            self.assertEqual(d["action"], "WAIT_DEPENDENCY")
        inp["existing_commitments"] = [dict(target, id="c1")]
        ev.update(operation="UPDATE")
        for text in ("Could we move it to 3 PM?", "Moving it to 4 PM"):
            inp["messages"][-1]["text"] = text
            d, = schedule_events(out, inp["current_user_id"], input_obj=inp, policy_mode="hardened")
            self.assertEqual(d["action"], "HOLD_FOR_REVIEW")

    def test_candidate_mix_and_pinned_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reliability.build(root)
            lines = (root / "continuation.jsonl").read_text("utf8").splitlines()
            self.assertEqual(len(lines), 384)
            for r in map(json.loads, lines):
                inp = json.loads(r["prompt"].split("\n\nINPUT:\n")[1])
                self.assertFalse(validate_input(inp))
                self.assertFalse(validate_output(json.loads(r["completion"]), inp, strict_timezone=True))
            for r in reliability.conversations(True):
                self.assertEqual(ground_prediction(r["expected_output"], r["input"]), r["expected_output"])
            for f in ("adapter_config.json", "adapter_model.safetensors", "tokenizer.json"):
                (root / f).touch()
            argv = ["run", "--work-dir", str(ROOT), "--adapter-in", tmp, "--output-dir", tmp, "--base-revision", "a"*40]
            with patch.object(sys, "argv", argv), patch.object(run_kaggle_gpu, "run") as run:
                run_kaggle_gpu.main()
            commands = [c.args[0] for c in run.call_args_list]
            models = [c for c in commands if "--model-id" in c]
            self.assertEqual(len(models), 7)
            for cmd in models:
                self.assertEqual(cmd[cmd.index("--revision")+1], "a"*40)
            self.assertEqual(sum("--require-eos" in c and "--decision-audit" in c for c in commands), 3)
