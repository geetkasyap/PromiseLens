"""Conservative corrections to validated proposals. Never authorize a new alarm."""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

# Only recover an explicit first-person undertaking with a known object.
# Full-turn matching excludes reports of speech, questions, denials and instructions.
_REVIEW = re.compile(
    r"(?:(?:haan|ha|ok|ठीक है|हाँ)[, ]+)?(?:(?:main|mai|मैं)\s+)?"
    r"(?:(?:kal (?:wala|wali)|कल वाल[ाी]|woh|वो)\s+)?"
    r"(?P<object>doc(?:ument)?|file|report|draft|pdf|डॉक्यूमेंट|फाइल|फ़ाइल|रिपोर्ट|ड्राफ्ट)"
    r"\s+(?:(?:main|mai|मैं)\s+)?(?:dekh|check|review|देख|चेक)\s*"
    r"(?:kar\s*|कर\s*)?(?:lunga|loonga|lungi|loongi|लूंगा|लूँगा|लूंगी|लूँगी)"
    r"(?:[, ]+(?:timing|time|waqt|टाइम|समय)\s+(?:abhi |अभी )?(?:pata nahi|pata nhi|fix nahi|पता नहीं))?[.! ]*",
    re.I,
)
_OBJECTS = {"doc": "document", "डॉक्यूमेंट": "document", "फाइल": "file", "फ़ाइल": "file",
            "रिपोर्ट": "report", "ड्राफ्ट": "draft", "pdf": "PDF"}
_NEXT = r"tomorrow|rey?pu|రేపు|na+lai(?:kku)?|நாளை|kal|कल"
_DAY = rf"(?P<day>{_NEXT}|today|ఈరోజు|ivala|inn?i[kq]+u|இன்று|aaj|आज)"
_WINDOWS = {
    "morning": r"morning|podd?h?una|udd?ayam|పొద్దున|ఉదయం|ka+lai(?:la)?|காலை|subah|सुबह",
    "afternoon": r"afternoon|madhyanam|మధ్యాహ్నం|மதியம்|dopahar|दोपहर",
    "evening": r"evening|saayantram|సాయంత్రం|மாலை|shaam|शाम",
    "night": r"night|ra+tri|ra+thri|రాత్రి|இரவு|ra+t|रात",
    "after_lunch": r"after lunch|lunch ke baad|lunch tarvata|lunch apram",
}
_WINDOW = re.compile(
    r"(?<!\w)" + _DAY + r"\s+(?:" + "|".join(f"(?P<{k}>{v})" for k, v in _WINDOWS.items())
    + r")(?!\w)(?:\s+(?:lunch kante mundu|భోజనానికి ముందు|before lunch|kulla|kalla|lopu|तक|tak)(?!\w))?", re.I,
)
_TOMORROW = re.compile(_NEXT, re.I)
_TENTATIVE = re.compile(
    r"(?<!\w)(?:no guarantees?|guaranteed? (?:illa|ledu|nahi)|try (?:pann?u?ren|chest[ah]+|karunga)"
    r"|nu paa?[kr]+u?ren|sure illa|pakka nahi|koshish|i(?:'ll| will) try|முயற்சி|உத்தரவாதம் இல்லை|గ్యారంటీ లేదు|कोशिश)(?!\w)", re.I,
)
_CONDITION = re.compile(
    r"(?<!\w)(?:if|unless|provided|only after|depends|agar|jab|अगर|जब|chesth?e|aithe|vasth?e|"
    r"approve\w*|approval|sign.off|once|pending|ok ante|ok sonna|வந்தா|கிடைச்சா|என்றால்|vandh?a|kedacha|irundh?a)(?!\w)"
    r"|(?:చేస్తే|వస్తే|ఒప్పుకుంటే|வந்தால்|கிடைத்தால்|கொடுத்தால்)", re.I,
)
_NEGATIVE = re.compile(r"(?<!\w)(?:can't|won't|cannot|will not|nahi (?:kar|dekh|bhej)|pampalenu|mudiyathu|mudiyaadhu|नहीं (?:देख|कर|भेज)|పంపలేను|மாட்டேன்)(?!\w)", re.I)
_UNKNOWN_TIME = re.compile(r"(?:time|timing|समय|टाइम)\s+(?:abhi |अभी )?(?:pata nahi|pata nhi|fix nahi|पता नहीं)", re.I)
_APPROVAL = re.compile(r"(?<!\w)([A-Z][a-z]{1,30}) approve chesth?e(?: ne)?[.! ]*$")
_UNCLEAR = re.compile(r"""[?"“”0-9]|(?<!\w)(?:not|instead|or|ya|nahi|kaadu|vendam|కాదు|வேண்டாம்|नहीं)(?!\w)""", re.I)
_DAY_WORD = re.compile(r"(?<!\w)" + _DAY + r"(?!\w)", re.I)


def _missed_review(inp):
    msgs = inp["messages"]
    if len(msgs) != 1 or len(inp["participants"]) != 2 or inp.get("existing_commitments"):
        return None
    msg = msgs[0]
    owner = inp["current_user_id"]
    if msg["speaker_id"] != owner or msg.get("quoted_text"):
        return None
    match = _REVIEW.fullmatch(" ".join(msg["text"].split()))
    if not match:
        return None
    obj = match["object"].lower()
    return {
        "operation": "CREATE", "target_commitment_id": None, "owner_id": owner,
        "recipient_ids": [p["id"] for p in inp["participants"] if p["id"] != owner],
        "task": "Review the " + _OBJECTS.get(obj, obj), "commitment_type": "FIRM",
        "state": "PENDING", "conditions": [], "review_required": True,
        "evidence_message_ids": [msg["id"]],
        "due": {"kind": "UNSPECIFIED", "date": None, "datetime": None, "window": None,
                "expression": None, "timezone": inp["timezone"]},
    }


def ground_prediction(payload, inp):
    """Use only validated, cited text. Leave the raw prediction intact for scoring."""
    if not payload["events"]:
        missed = _missed_review(inp)
        return {**payload, "events": [missed]} if missed else payload

    messages = {m["id"]: m for m in inp["messages"]}
    events = []
    for event in payload["events"]:
        ev = event.copy()
        events.append(ev)
        if ev["operation"] not in {"CREATE", "UPDATE", "MARK_UNBLOCKED"}:
            continue
        cited = [messages[mid] for mid in ev["evidence_message_ids"]]
        owners = [m for m in cited if m["speaker_id"] == ev["owner_id"]]
        if not owners:
            continue
        texts = [m["text"] for m in owners]
        if any(_NEGATIVE.search(t) or _UNKNOWN_TIME.search(t) for t in texts):
            ev["review_required"] = True
        tentative = any(_TENTATIVE.search(t) for t in texts)
        dependency = any(_CONDITION.search(t) for t in texts)
        if tentative or (dependency and ev["commitment_type"] != "CONDITIONAL" and ev["operation"] != "MARK_UNBLOCKED"):
            ev["review_required"] = True

        # ponytail: don't infer clause-to-task links across events or competing turns.
        single = len(owners) == len(payload["events"]) == 1 and not owners[0].get("quoted_text")
        text = texts[0]
        if single and ev["operation"] == "CREATE" and len(cited) == len(messages):
            if _UNKNOWN_TIME.search(text) and _REVIEW.fullmatch(" ".join(text.split())):
                ev["due"] = dict(kind="UNSPECIFIED", date=None, datetime=None, window=None,
                                 expression=None, timezone=inp["timezone"])
            if tentative and not any(_CONDITION.search(m["text"]) for m in cited) and (
                not ev["conditions"] or (len(cited) == len(ev["conditions"]) == 1
                    and re.search(r"guaranteed? illa|உத்தரவாதம் இல்லை", text, re.I)
                    and ev["conditions"][0].casefold().endswith(" is received")
                    and not re.search(r"receiv|vand|kida|கிடை|வந்த", text, re.I))
            ):
                ev.update(commitment_type="TENTATIVE", state="PENDING", conditions=[])
            approval = _APPROVAL.search(text)
            if approval and len(ev["conditions"]) == 1 and ev["commitment_type"] == "CONDITIONAL":
                name = approval[1]
                target = re.fullmatch(re.escape(name) + r" approves (?:the )?([\w-]+)", ev["conditions"][0], re.I)
                if target and target[1].lower() != "it" and not any(target[1].lower() in m["text"].lower() for m in cited):
                    ev.update(conditions=[name + " approves it"], review_required=True)

        matches = [match for t in texts for match in _WINDOW.finditer(t)]
        if not matches:
            continue
        if not single or len(matches) != 1 or len(_DAY_WORD.findall(text)) != 1 or (
            ev["operation"] == "CREATE" and _UNCLEAR.search(text)
        ):
            if len(payload["events"]) > 1 and not any(m[0] in (ev["due"]["expression"] or "") for m in matches):
                continue
            ev["review_required"] = True
            continue
        match = matches[0]
        window = next(k for k in _WINDOWS if match[k])
        try:
            zone = timezone.utc if inp["timezone"] in {"Z", "UTC"} else ZoneInfo(inp["timezone"])
            local = datetime.fromisoformat(owners[0]["timestamp"].replace("Z", "+00:00")).astimezone(zone)
            day = local.date() + timedelta(days=int(bool(_TOMORROW.fullmatch(match["day"]))))
        except (KeyError, OverflowError, ValueError):
            ev["review_required"] = True
            continue
        due = {"kind": "TIME_WINDOW", "date": day.isoformat(), "window": window,
               "datetime": None, "expression": match[0], "timezone": inp["timezone"]}
        if any(due[k] != ev["due"][k] for k in ("kind", "date", "window", "timezone")) or (
            ev["operation"] == "CREATE" and (ev["due"]["expression"] or "") != match[0]
        ):
            ev["review_required"] = True
            if ev["operation"] == "CREATE" and len(cited) == len(messages):
                ev["due"] = due
    return {**payload, "events": events}
