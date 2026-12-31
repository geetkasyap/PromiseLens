"""Build a small continuation mix and separate, synthetic development conversations."""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("data", "evaluation", "inference")]
from generate_dataset import _make_base_event, _write_jsonl
from scheduler import schedule_events
from validator import _conv_fingerprint, validate_input, validate_output

# Optional request | reply. An empty verb means no commitment. Each training
# family has multiple objects. Dev uses separate objects and phrasings.
TRAIN = [
    ("hi", "haan {x} main dekh loonga, time fix nahi", "Review"),
    ("hi", "kal wali {x} check kar lungi, abhi time nahi pata", "Review"),
    ("hi", "{x} dekhi?|haan, main dekh lunga", "Review"),
    ("hi", "{x} main dekh nahi paunga", ""),
    ("hi", "मैं {x} देख लूँगी, टाइम अभी पता नहीं", "Review"),
    ("hi", "कल वाली {x} कल ही देख ली थी", ""),
    ("hi", "भेज दोगे {x}?|कल सुबह भेज दूँगा", "Send", "कल सुबह", 1, "morning"),
    ("hi", "{x} aaj shaam tak bhejne ki koshish karunga", "Send", "aaj shaam tak", 0, "evening", "TENTATIVE"),
    ("hi", "agar Neha approve kare toh {x} kal raat bhejunga", "Send", "kal raat", 1, "night", "Neha approves it"),
    ("hi", "आज रात {x} भेजने की कोशिश करूँगा", "Send", "आज रात", 0, "night", "TENTATIVE"),
    ("hi", "aaj 5 PM tak {x} bhej dunga", "Send", "aaj 5 PM tak", 0, "17:00"),
    ("hi", "usne bola '{x} dekh lunga'", ""),
    ("te", "{x} kavali|sare repu podduna pampistha", "Send", "repu podduna", 1, "morning"),
    ("te", "repu udayam {x} pampista, Meera approve chesthe", "Send", "repu udayam", 1, "morning", "Meera approves it"),
    ("te", "ivala raatri {x} share chestha", "Share", "ivala raatri", 0, "night"),
    ("te", "{x} send cheyava|repu morning before lunch ista, Dev approve chestene", "Send", "repu morning before lunch", 1, "morning", "Dev approves it"),
    ("te", "రేపు ఉదయం {x} పంపిస్తాను", "Send", "రేపు ఉదయం", 1, "morning"),
    ("te", "అను ఓకే చేస్తే రేపు పొద్దున {x} పంపుతాను", "Send", "రేపు పొద్దున", 1, "morning", "Anu approves it"),
    ("te", "ఈరోజు రాత్రి {x} పంపడానికి ప్రయత్నిస్తాను, గ్యారంటీ లేదు", "Send", "ఈరోజు రాత్రి", 0, "night", "TENTATIVE"),
    ("te", "రేపు ఉదయం {x} పంపలేను", ""),
    ("te", "repu podduna {x} pampagalava?", ""),
    ("te", "{x} ninna pampesa", ""),
    ("te", "repu 11 AM ki {x} pampistha", "Send", "repu 11 AM", 1, "11:00"),
    ("te", "repu madhyanam {x} pampadaniki try chestha", "Send", "repu madhyanam", 1, "afternoon", "TENTATIVE"),
    ("ta", "inniku night {x} anuppa try panren, guarantee illa", "Send", "inniku night", 0, "night", "TENTATIVE"),
    ("ta", "{x} venum|seri, naalaikku kaalaila anuppuren", "Send", "naalaikku kaalaila", 1, "morning"),
    ("ta", "நாளை காலை {x} அனுப்ப முயற்சி செய்கிறேன்", "Send", "நாளை காலை", 1, "morning", "TENTATIVE"),
    ("ta", "இன்று இரவு {x} அனுப்புவேன்", "Send", "இன்று இரவு", 0, "night"),
    ("ta", "மீரா ஒப்புதல் கொடுத்தால் நாளை காலை {x} அனுப்புவேன்", "Send", "நாளை காலை", 1, "morning", "Meera approves it"),
    ("ta", "inniku night kulla {x} anuppuren, Anu approval vandha mattum", "Send", "inniku night kulla", 0, "night", "Anu approves it"),
    ("ta", "{x} anuppa mudiyathu da", ""),
    ("ta", "இன்று இரவு {x} அனுப்ப முடியுமா?", ""),
    ("ta", "நேற்றே {x} அனுப்பிவிட்டேன்", ""),
    ("ta", "inniku 4 PM ku {x} anuppuren", "Send", "inniku 4 PM", 0, "16:00"),
    ("ta", "inniku after lunch {x} share panren", "Share", "inniku after lunch", 0, "after_lunch"),
    ("ta", "naalai night {x} anuppalaam nu paakuren", "Send", "naalai night", 1, "night", "TENTATIVE"),
]

DEV = [
    ("hi", "woh {x} dekh lungi, timing abhi pata nhi", "Review"),
    ("hi", "भाई, {x} मैं जाँच लूँगा। कब, पता नहीं", "Review"),
    ("hi", "{x} कौन देखेगा?|मैं देख लेता हूँ", "Review"),
    ("hi", "kya main {x} dekh lu?", ""),
    ("hi", "kal ki {x} dekh li maine", ""),
    ("hi", "मैं {x} नहीं देख पाऊँगा", ""),
    ("hi", "aaj raat {x} bhejunga shayad, pakka nahi", "Send", "aaj raat", 0, "night", "TENTATIVE"),
    ("hi", "राज की मंज़ूरी मिली तो कल दोपहर {x} भेजूँगा", "Send", "कल दोपहर", 1, "afternoon", "Raj approves it"),
    ("hi", "theek, {x} kal 10 AM se pehle bhej dungi", "Send", "kal 10 AM", 1, "10:00"),
    ("hi", "उसने लिखा था 'मैं {x} देख लूँगा'", ""),
    ("te", "{x} ready aa?|reypu poddhuna pampista le", "Send", "reypu poddhuna", 1, "morning"),
    ("te", "{x} please|రేపు ఉదయం భోజనానికి ముందు పంపుతా, లత ఒప్పుకుంటేనే", "Send", "రేపు ఉదయం భోజనానికి ముందు", 1, "morning", "Latha approves it"),
    ("te", "repu podduna {x} pampalenu ra", ""),
    ("te", "ఈరోజు రాత్రి {x} పంపగలవా?", ""),
    ("te", "Kiran ok ante repu poddhuna {x} ista", "Send", "repu poddhuna", 1, "morning", "Kiran approves it"),
    ("te", "రేపు రాత్రి {x} పంపటానికి చూస్తా, హామీ ఇవ్వలేను", "Send", "రేపు రాత్రి", 1, "night", "TENTATIVE"),
    ("te", "ivala 6 PM lopu {x} share chesta", "Share", "ivala 6 PM", 0, "18:00"),
    ("te", "నిన్న రాత్రే {x} పంపాను కదా", ""),
    ("te", "repu morning {x} pampadaniki try chesta, guarantee ledu", "Send", "repu morning", 1, "morning", "TENTATIVE"),
    ("te", "{x} raaledu|avuna? malli check chey", ""),
    ("ta", "indha {x} iniku night kulla anuppa paakren, sure illa", "Send", "iniku night kulla", 0, "night", "TENTATIVE"),
    ("ta", "{x} கிடைக்குமா?|இன்று இரவு அனுப்பப் பார்க்கிறேன், உத்தரவாதம் இல்லை", "Send", "இன்று இரவு", 0, "night", "TENTATIVE"),
    ("ta", "Arun ok sonna mattum naalai kaalai {x} share panren", "Share", "naalai kaalai", 1, "morning", "Arun approves it"),
    ("ta", "நாளை காலை {x} அனுப்ப மாட்டேன்", ""),
    ("ta", "{x} inniku night anuppuviya?", ""),
    ("ta", "நேற்று {x} அனுப்பினேனே", ""),
    ("ta", "{x} ready?|naalaikku 3 PM kulla send panren pa", "Send", "naalaikku 3 PM", 1, "15:00"),
    ("ta", "சரி, நாளை இரவு {x} அனுப்பிடறேன்", "Send", "நாளை இரவு", 1, "night"),
    ("ta", "inniku night {x} anuppa mudiyaadhu", ""),
    ("ta", "இன்று மாலை {x} அனுப்ப முயற்சிப்பேன்", "Send", "இன்று மாலை", 0, "evening", "TENTATIVE"),
]


def conversations(dev=False):
    objects = ["checklist"] if dev else ["brief", "invoice", "outline", "summary"]
    for i, (lang, template, verb, *timing) in enumerate(DEV if dev else TRAIN):
        for j, obj in enumerate(objects):
            family = f"mix_{'dev' if dev else 'train'}_{i:02d}"
            parts = template.format(x=obj).split("|")
            stamp = datetime.fromisoformat("2026-12-31T09:15:00+05:30") + timedelta(days=j * 9)
            owner, other = ("u1", "u2") if (i + j) % 2 else ("u2", "u1")
            messages = [{"id": "m1", "speaker_id": other, "text": parts[0],
                         "timestamp": (stamp - timedelta(minutes=3)).isoformat()}] if len(parts) == 2 else []
            messages.append({"id": f"m{len(parts)}", "speaker_id": owner, "text": parts[-1],
                             "timestamp": stamp.isoformat(), **({"reply_to": "m1"} if messages else {})})
            inp = {"schema_version": "1.0", "current_user_id": owner,
                   "participants": [{"id": "u1", "name": "Ali"}, {"id": "u2", "name": "Isha"}],
                   "timezone": "Asia/Kolkata", "channel": ["chat", "teams", "sms", "whatsapp"][(i+j) % 4],
                   "messages": messages, "existing_commitments": []}
            events = []
            if verb:
                due = dict(kind="UNSPECIFIED", date=None, datetime=None, expression=None, timezone=inp["timezone"], window=None)
                mode, condition = "FIRM", []
                if timing:
                    expr, offset, win, *condition = timing
                    day = (stamp.date() + timedelta(days=offset)).isoformat()
                    if expr not in parts[-1]:
                        raise ValueError(f"Missing evidence in {family}")
                    due.update(expression=expr, date=day)
                    if ":" in win:
                        due.update(kind="EXACT", datetime=f"{day}T{win}:00+05:30")
                    else:
                        due.update(kind="TIME_WINDOW", window=win)
                    if condition:
                        mode = "TENTATIVE" if condition[0] == "TENTATIVE" else "CONDITIONAL"
                events.append(_make_base_event(
                    "CREATE", None, owner, [other], f"{verb} the {obj}", mode,
                    "CONDITIONAL" if mode == "CONDITIONAL" else "PENDING", due,
                    condition if mode == "CONDITIONAL" else [], [m["id"] for m in messages],
                    not timing or mode == "TENTATIVE"))
            yield {"id": f"{family}_{j}", "input": inp, "expected_output": {"schema_version": "1.0", "events": events},
                   "metadata": {"scenario_family_id": family, "language": lang + "-en",
                                "script": "Latin" if template.isascii() else "mixed",
                                "category": "informal_conversation", "provenance": "synthetic_unreviewed",
                                "split": "dev" if dev else "train"}}


def build(out: Path):
    def load(path):
        return list(map(json.loads, path.read_text("utf8").splitlines()))

    frozen = [r for p in (ROOT / "benchmark").glob("*.jsonl") for r in load(p)]
    prior = load(ROOT / "data/train_v2_2000.jsonl")
    seen = {_conv_fingerprint(r["input"]) for r in frozen + prior + load(ROOT / "data/train.jsonl")}
    dev, train = list(conversations(True)), list(conversations())
    for row in dev + train:
        inp = row["input"]
        errors = validate_input(inp) + validate_output(row["expected_output"], inp, strict_timezone=True)
        fp = _conv_fingerprint(inp)
        if errors or fp in seen:
            raise ValueError((row["id"], errors or "duplicate conversation"))
        seen.add(fp)
    # Rehearse other languages, negatives and lifecycle operations without stale deadlines.
    rng = random.Random(42)
    replay = []
    blocked = {_conv_fingerprint(r["input"]) for r in frozen + dev + train}
    rng.shuffle(prior)
    for row in prior:
        inp = row["input"]
        fp = _conv_fingerprint(inp)
        latest = max(datetime.fromisoformat(m["timestamp"]) for m in inp["messages"])
        if fp in blocked or any(e["due"]["kind"] == "EXACT" and datetime.fromisoformat(e["due"]["datetime"]) <= latest
                                for e in row["expected_output"]["events"]):
            continue
        output = row["expected_output"]
        if validate_input(inp) or validate_output(output, inp, strict_timezone=True):
            continue
        conflicts = {"temporal_word_date_conflict", "ownership_drift_rejected", "source_evidence_correction",
                     "stale_deadline_expired", "unauthorized_update_speaker"}
        if any(conflicts.intersection(a["review_reasons"])
               for a in schedule_events(output, inp["current_user_id"], input_obj=inp)):
            continue
        blocked.add(fp)
        replay.append(row)
        if len(replay) == 240:
            break
    if len(replay) != 240:
        raise ValueError("Insufficient clean rehearsal examples")
    prompt = (ROOT / "schema/system_prompt.txt").read_text("utf8").strip()
    _write_jsonl(out / "informal_dev.jsonl", dev)
    _write_jsonl(out / "informal_train.jsonl", train)
    _write_jsonl(out / "continuation.jsonl", [
        {"prompt": prompt + "\n\nINPUT:\n" + json.dumps(r["input"], ensure_ascii=False),
         "completion": json.dumps(r["expected_output"], ensure_ascii=False)} for r in train + replay])
    print(f"Prepared {len(train)} targeted + {len(replay)} rehearsal rows and {len(dev)} synthetic dev rows in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "release/reliability")
    build(parser.parse_args().out_dir)
