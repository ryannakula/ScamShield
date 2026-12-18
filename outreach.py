"""Transparent outreach features. No employer identity, domain or dataset markers."""
import re
import numpy as np

RULES = {
    "Weekly or daily earnings": r"\b(?:week(?:ly)?|day|daily)\b.{0,28}\$\s*\d|\$\s*\d[\d.,]*(?:\s*cad)?\s*(?:a |per |each |/)?\s*(?:week|day|daily)|\bweekly (?:pay|income|salary)\b",
    "Private contact": r"\b(?:telegram|whatsapp|signal app|text (?:me|your|the|requested)|alternate email|personal (?:email|e-mail|phone)|non.school email)\b",
    "Personal data request": r"\b(?:full name|home address|mailing address|student id|date of birth|bank details|physical address|phone number|credit card)\b",
    "Direct solicitation": r"\b(?:dear (?:student|applicant|candidate|potential)|hello (?:student|individual)|if (?:you are )?interested|kindly (?:send|contact|reply|respond)|reply (?:to|with)|i am (?:looking|offering|sharing)|your resume (?:has|online)|you have been selected)\b",
    "Casual work offer": r"\b(?:personal assistant|part.time|work from home|mystery shoppers?|few hours|flexible hours|research assistant|remote assistant|little or no experience)\b",
    "Money movement": r"\b(?:refundable (?:security )?deposit|purchase gift cards?|deposit (?:a |the |your )?check|processing fee|cash (?:a |the )?check|receive payments|send money|registration fee|pay upfront|money orders?)\b",
    "Immediate start": r"\b(?:urgently (?:required|needed)|start immediately|immediate start|no interview|immediate employment)\b"
}


def cues(text):
    text = " ".join(text.lower().split())
    return [k for k, pattern in RULES.items() if re.search(pattern,text)]


def priority(matches):
    strong = {"Weekly or daily earnings","Private contact","Personal data request","Money movement"}
    return len(matches) >= 2 and (bool(strong.intersection(matches)) or len(matches)>=3)


def score(tree, full, matches, weight):
    raw = weight*tree+(1-weight)*full
    return np.where([priority(m) for m in matches], np.maximum(.8,raw), raw)


def evidence(text):
    # Ignore locally negated requests, including warnings about check scams.
    normalized = " ".join(text.lower().split())
    cleaned = re.sub(r"\b(?:never|will not|do not|don't|does not|no|won't|would not)\b[^.!?]{0,155}", " ", normalized)
    matches = cues(cleaned)
    structured = sum(bool(re.search(pattern, normalized)) for pattern in [
        r"\b(?:qualifications|requirements|responsibilities|what you.ll do)\b",
        r"\b(?:benefits|health insurance|dental|equity|401k|paid time off)\b",
        r"\b(?:experience|degree|proficiency|bachelor|preferred skills)\b",
        r"\b(?:equal opportunity|discrimination|reasonable accommodation|protected status)\b"
    ])
    if len(matches) == 2 and "Casual work offer" in matches and "Weekly or daily earnings" in matches:
        if not re.search(r"assistant|personal|interested|contact|student|reply|application|apply now",cleaned):
            matches.remove("Casual work offer")
    return matches, structured >= 2 and len(normalized.split()) >= 200


def adjusted(raw, signals):
    matches, structured = signals
    if priority(matches):
        return max(.8, raw)
    # Require stronger model evidence in a structured vacancy near the boundary.
    if structured and not matches:
        return raw * .75
    return raw



def guarded(raw, signals):
    """Separate direct outreach from structured vacancies."""
    matches, structured = signals
    if structured:
        if len(matches) >= 3 and "Money movement" in matches:
            return max(.8, raw)
        return raw * .6 if raw < .5 else raw
    distinct = set(matches) - {"Private contact", "Personal data request"}
    if (priority(matches) and distinct) or {"Direct solicitation", "Casual work offer"} <= set(matches):
        return max(.8, raw)
    return raw

def previous_outreach(raw, text):
    """Keep v1 decisions and escalate short, targeted offers with corroboration."""
    signals = evidence(text)
    matches, structured = signals
    base = guarded(raw, signals)
    s = " ".join(text.lower().replace("\u2019", "'").split())
    if structured or len(s.split()) > 320 or re.search(
        r"\b(?:never|do not|don't|will not|won't|scams?|phishing|beware|fraudulent)\b", s
    ):
        return base, matches
    targeted = re.search(
        r"\b(?:you (?:have been|were|are)|you've been) (?:recommended|selected|shortlisted|approved|chosen|assigned|pre-?approved)"
        r"|\b(?:offer(?:ing)? you (?:a|the) (?:job|position|role|remote|part.time|personal assistant)|job offer.{0,36}approved|accept (?:a|the|your) (?:job|position)|reached out to you earlier)\b", s)
    role = re.search(r"\b(?:assistants?|internships?|remote|work from home|part[ -]time|freelance|student employment|flexible hours)\b", s)
    action = re.search(r"\b(?:reply|respond|contact (?:me|us)|send (?:me|your)|text me|visit .{0,25}portal|accept (?:a|the|your) (?:job|position))\b", s)
    pay = "Weekly or daily earnings" in matches or re.search(
        r"\b(?:paid|pay|salary|earn|compensation)\b.{0,30}\$\s*\d.{0,35}\b(?:weekly|week|daily|day)\b", s)
    if targeted and (role or (action and re.search(r"\b(?:job|employment|position)\b", s))):
        return max(.8, base), matches + ["Targeted offer or selection", "Flexible role" if role else "Direct response requested"]
    if role and pay and (action or re.search(r"\b(?:student|personal|research) assistant\b", s)):
        return max(.8, base), list(dict.fromkeys(matches + ["Weekly or daily earnings", "Assistant role or direct application"]))
    return base, matches


def outreach_check(raw, text):
    """Require a recruiting context and a corroborating request."""
    score, matches = previous_outreach(raw, text)
    s = " ".join(text.lower().replace("\u2019", "'").split())
    if len(s.split()) > 450 or re.search(
        r"\b(?:never|do not|don't|will not|won't|scams?|phishing|beware|fraudulent|avoid)\b", s
    ):
        return score, matches
    remote = re.search(r"\b(?:remote(?:ly)?|work from home)\b", s)
    research = re.search(r"\b(?:research (?:assistants?|associates?|aides?)|student researchers?)\b", s)
    weekly = re.search(r"(?:\bpaid weekly|\bweekly (?:salary|pay|compensation)|\$\s*\d+(?:\s*\(usd\))?\s*(?:per week|weekly))\b", s)
    extra = []
    if research and remote and weekly:
        if re.search(r"\b(?:via|by|send a) text message\b|\btext (?:the )?professor\b", s):
            extra = ["Recruitment by text message"]
        elif re.search(r"\b(?:send|submit|provide|forward)\b.{0,110}\b(?:student id|class schedule|student card)\b", s):
            extra = ["Request for student documents"]
        elif re.search(r"\bdear students?\b", s) and re.search(r"\bclick here\b.{0,55}\b(?:apply|application)\b", s):
            extra = ["Direct application link"]
        if extra:
            extra += ["Remote research role", "Weekly pay"]
    if (re.search(r"\b(?:assigned responsibilities|selected for the role|acknowledged for the role|new hire|onboarding)\b", s)
            and re.search(r"\b(?:office supplies|office equipment|work equipment)\b", s)
            and re.search(r"\b(?:pricing|purchase|order|buy)\b", s)
            and re.search(r"\b(?:within (?:the|one|an) hour|immediately|right away)\b", s)):
        extra += ["Urgent equipment task during onboarding"]
    return (max(score, .8), matches + extra) if extra else (score, matches)
