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


def research_outreach(raw, text):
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


def locked_outreach(raw, text):
    """Escalate corroborated requests, preserving the previous cutoff and rules."""
    score, matches = research_outreach(raw, text)
    s = " ".join(text.lower().replace("\u2019", "'").split())
    # Keep warnings and routine vacancy descriptions out of the new rules.
    if len(s.split()) > 800 or re.search(
        r"\b(?:never|do not (?!miss)|don't|will not|won't|scams?|phishing|beware|fraudulent|avoid)\b", s
    ):
        return score, matches
    extra = []
    if (re.search(r"\b(?:ssn|social security number)\b", s)
            and re.search(r"\b(?:state id|driver'?s? licen[cs]e|passport)\b", s)
            and re.search(r"\b(?:submit|send|email|forward)\b.{0,130}\b(?:via|by|to)\b.{0,15}\be-?mail\b", s)):
        extra.append("Identity documents and SSN requested by email")
    if (re.search(r"\bdear beneficiary\b", s) and "job offer" in s
            and re.search(r"\b(?:kindly|proceed)\b.{0,95}\bapply here\b", s)):
        extra.append("Generic beneficiary greeting with direct application request")
    if (re.search(r"\b(?:interview|shortlisted)\b", s)
            and re.search(r"\b(?:accreditation|verification|identification) code\b", s)
            and re.search(r"\breply\b.{0,90}\b(?:teams|skype|zoom)\b.{0,20}\b(?:id|username)\b", s)):
        extra.append("Interview code and messaging account ID request")
    if (re.search(r"\bfull name\b.{0,90}\byear of study\b", s)
            and re.search(r"\b(?:send|submit|contact|include)\b.{0,145}\bfull name\b", s)
            and (re.search(r"\b(?:weekly stipend|stipend.{0,20}weekly)\b", s)
                 or re.search(r"\bto receive the job description\b", s))):
        extra.append("Student details requested for stipend or job description")
    if ("personal assistant" in s and re.search(r"\$\s*\d{2,}", s)
            and re.search(r"\b(?:less than|under|only)\s+\d+\s+hours?\b", s)
            and re.search(r"\b(?:follow|click)\s+(?:the|this) link\b", s)):
        extra.append("Assistant pay promise with minimal hours and application link")
    return (max(score, .8), matches + extra) if extra else (score, matches)


def deposit_outreach(raw, text):
    """Post-audit follow-up for checks sent as attachments to buy supplies."""
    score, matches = locked_outreach(raw, text)
    s = " ".join(text.lower().split())
    if (len(s.split()) <= 450
            and not re.search(r"\b(?:never|do not|don't|won't|will not|avoid|beware|scams?|phishing|fraudulent)\b", s)
            and re.search(r"\b(?:paycheck|paycheque|check|cheque)\b", s)
            and re.search(r"\b(?:attached|attachment|pdf)\b", s)
            and re.search(r"\b(?:office supplies|work equipment|office equipment)\b", s)
            and re.search(r"\b(?:mobile deposit|mobile check deposit|deposit.{0,35}banking app)\b", s)):
        return max(score, .8), matches + ["Attached check for supplies with mobile deposit instructions"]
    return score, matches


def screening_outreach(raw, text):
    """Look for corroborating actions, not a tutoring or research title alone."""
    score, cues_seen = deposit_outreach(raw, text)
    s = " ".join(text.lower().replace("\u2019", "'").split())
    if len(s.split()) > 450 or re.search(
        r"\b(?:never|do not|don't|won't|will not|avoid|beware|scams?|phishing|fraudulent|warning)\b", s
    ):
        return score, cues_seen
    reasons = []
    if re.search(r"\b(?:tutor|tutoring|lessons?)\b", s):
        if (re.search(r"\b(?:check|cheque|money order|advance payment|pay in advance)\b", s)
                and re.search(r"\b(?:mailing address|home address|your address|name,? (?:and )?address|send.{0,30}address)\b", s)):
            reasons.append("Tutoring payment with a personal address request")
        if ("caregiver" in s and re.search(r"\b(?:son|daughter|child)\b", s)
                and re.search(r"\b(?:total cost|total fee|full cost)\b", s)
                and re.search(r"\b(?:reply|email me|respond)\b", s)):
            reasons.append("Third-party tutoring arrangement with a lump-sum quote request")
    if (re.search(r"\b(?:passport|driver'?s? licen[cs]e|government id)\b", s)
            and re.search(r"\b(?:date of birth|birth date|dob)\b", s)
            and re.search(r"\b(?:forward|send|submit|reply)\b.{0,120}\b(?:email|e-mail)\b", s)):
        reasons.append("Request for birth date and identity document by email")
    if (re.search(r"\bresearch assistants?\b", s) and re.search(r"\bremote(?:ly)?\b", s)
            and re.search(r"\b(?:to get|to receive|for) (?:more |further )?(?:information|details)\b", s)
            and re.search(r"\b(?:submit|send|forward)\b.{0,45}\bresume\b.{0,60}\b(?:functional|active|working) (?:phone |mobile )?number\b", s)):
        reasons.append("Remote research details withheld pending resume and contact number")
    if (re.search(r"\b(?:represent (?:this|our) company|represent us)\b", s)
            and re.search(r"\b(?:in your (?:area|region|country)|local representative)\b", s)
            and re.search(r"\b(?:divulge|disclose|reveal)\b.{0,40}\b(?:intent|details|proposal)\b", s)):
        reasons.append("Regional representation offer withholding its purpose")
    return (max(.8, score), cues_seen + reasons) if reasons else (score, cues_seen)


def public_service_duties(text):
    """Require both a public mandate and formal hiring or duty language."""
    if len(text.split()) < 140:
        return False
    mandate = re.search(
        r"\b(?:civil service|municipal|city government|citywide|city agency|"
        r"department of|public works|public health|public housing|city agencies)\b", text)
    duties = re.search(
        r"\b(?:under (?:the |general |direct )?(?:direction|supervision)|"
        r"permanent (?:status|title|appointment)|eligible list|competitive exam|"
        r"incumbent|duties|responsible for|selected candidate|will be responsible)\b", text)
    return bool(mandate and duties)


def municipal_outreach(raw, text):
    score, matches = screening_outreach(raw, text)
    s = " ".join(text.lower().replace("\u2019", "'").split())
    if len(s.split()) <= 400 and not re.search(
        r"\b(?:never|beware|avoid|phishing|scams?|do not|don't|fraudulent)\b", s
    ):
        reason = None
        if ("Weekly or daily earnings" in matches
                and re.search(r"\b(?:copy|paste)\b.{0,80}\b(?:address bar|web browser)\b", s)):
            reason = "Weekly pay paired with instructions to paste a link"
        elif (re.search(r"\b(?:all email recipients|school approved job)\b", s)
              and re.search(r"\$\d+", s) and "apply here" in s):
            reason = "Mass job offer with pay and an application link"
        elif (re.search(r"\b(?:research|internship)\b", s) and re.search(r"\$\s*\d+", s)
              and "full name" in s and re.search(r"\b(?:cell phone|via text)\b", s)
              and re.search(r"\b(?:alternate email|year of study|indicate interest)\b", s)):
            reason = "Paid research offer requesting personal contact details"
        if reason:
            return max(.8, score), matches + [reason]
    if (not matches and score < .70 and public_service_duties(s)
            and not re.search(r"\bapply (?:using|via|through|at) (?:the )?(?:below |following )?(?:link|url)\b", s)
            and not re.search(r"\b(?:send|submit|provide|reply|deposit|transfer|pay)\b.{0,65}"
                              r"\b(?:money|fee|check|bank|password|ssn|passport|gift card)\b", s)):
        return score * .44, ["Formal public service duties"]
    return score, matches


def administrative_duties(s):
    """Require both a reporting structure and detailed operational duties."""
    if len(s.split()) < 55:
        return False
    reporting = re.search(
        r"\b(?:under (?:the )?(?:general |direct |immediate |close )?(?:direction|supervision)|"
        r"reports? (?:directly )?to (?:the|a)|civil service|commissioner|bureau of|department of)\b", s)
    tasks = re.findall(
        r"\b(?:clerical|administrative|records|filing|correspondence|reports|data entry|"
        r"maintain|public|inspections|personnel|procedures|related duties|related work)\b", s)
    return bool(reporting and len(set(tasks)) >= 2)


def india_outreach(raw, text):
    return refine_outreach(*municipal_outreach(raw, text), text)


def refine_outreach(score, matches, text):
    s = " ".join(text.lower().replace("\u2019", "'").split())
    if len(s.split()) <= 400 and not re.search(
            r"\b(?:never|beware|avoid (?:paying|sending|sharing)|scams?|fraudulent|phishing|do not|don't (?:send|pay|share|click))\b", s):
        reason = None
        job = re.search(r"\b(?:jobs?|work|hiring|vacancy|salary|interview|recruiting|placement|naukri|kamai|kaam|bharti|kamaiye)\b", s)
        rupees = re.search(r"(?:₹|\brs\.?|\binr)\s*[\d,]+|\d\s*(?:rs|inr)\b", s)
        daily = re.search(r"\b(?:daily|per day|every day|roz|pratidin|a day)\b", s)
        contact = re.search(r"\b(?:whatsapp|telegram|wa\.me|click|join now|message me)\b", s)
        if job and re.search(r"\b(?:your|personal|own) bank account\b", s) and re.search(
                r"\b(?:receive|collect|accept|deposit)\b", s) and re.search(
                r"\b(?:transfer|forward|remit|wire)\b", s) and re.search(r"commission|keep \d+%", s):
            reason = "Job asks you to route payments through a personal account"
        elif rupees and re.search(r"\b(?:job|naukri|bharti|vacancy|placement|visa|joining)\b", s) and re.search(
                r"seedhi bharti|job pakki|bina interview|koi exam nahi|visa pakka|guaranteed (?:job|placement)", s):
            reason = "Guaranteed placement or visa with a rupee amount"
        elif rupees and re.search(r"registration|security deposit|joining fee|training fee|refundable (?:fee|deposit)", s) and re.search(
                r"ghar se|ghar baithe|typing|captcha|data entry|copy paste|interview|shortlisted|offer letter", s) and not re.search(
                r"\b(?:no|without|free|zero|nahi|not required|no need)\b", s):
            reason = "Fee language in a paid task or interview offer"
        elif rupees and re.search(r"per task|per review|per like|(?:5|five) star rating|like youtube videos", s) and (contact or daily):
            reason = "Paid ratings or tasks with a direct signup or daily earnings"
        elif rupees and re.search(r"processing fee|verification fee|permit fee|refundable (?:amount|deposit)|security fee|registration fee", s) and re.search(
                r"offer letter|appointment letter|selected|shortlisted|work permit|recruitment|interview", s) and re.search(
                r"pay|remit|transfer|gpay|phonepe|upi|charge", s) and not re.search(
                r"\b(?:no|without|zero|not required|does not|don't)\b", s):
            reason = "Payment requested for a job offer or work permit"
        elif re.search(r"salary account|onboarding|salary credit", s) and re.search(
                r"net ?banking (?:details|password)|upi pin|share (?:your |the )?otp|\.apk\b", s):
            reason = "Onboarding asks for banking access or an app installation"
        elif rupees and re.search(r"joining kit|starter kit", s) and re.search(
                r"passive income|adding \d+ people|unlimited income", s):
            reason = "Paid starter kit with recruitment income promises"
        elif job and rupees and daily and contact:
            reason = "Daily rupee earnings with a direct signup request"
        elif job and re.search(r"\b(?:upi|paytm|phonepe|gpay)\b", s) and re.search(
                r"\b(?:pay|send|transfer|deposit|bhejo|karo)\b", s) and re.search(
                r"\b(?:registration|security|joining|processing|interview|training) (?:fees?|deposit|charges?)\b", s):
            reason = "Recruitment fee requested through a payment app"
        elif ("full name" in s and "alternate email" in s and "campus address" in s
              and "cell phone" in s and re.search(r"\b(?:research|paid|pay)\b", s)):
            reason = "Paid role requesting multiple private student details"
        elif ("employment" in s and "students" in s and "kindly" in s
              and re.search(r"\battached\b.{0,140}\.(?:txt|zip|html|exe)\b", s)):
            reason = "Student employment pitch directing readers to an attachment"
        if reason:
            return max(.8, score), matches + [reason]
    if (not matches and score < .70 and administrative_duties(s)
            and not re.search(r"\b(?:apply (?:via|using|through)|whatsapp|telegram|upi|"
                              r"gift cards?|passport|ssn|deposit|send money|pay a fee|bank account|"
                              r"forward payments?|processing fee|reply to|click here)\b", s)):
        return score * .44, ["Formal reporting structure and administrative duties"]
    return score, matches


def india_risk(text):
    """Require linked risk cues. Neither a location nor an employer name is evidence."""
    s = " ".join(text.casefold().replace("\u2019", "'").split())
    if len(s.split()) > 400 or re.search(
            r"\b(?:beware|fraud alert|scam alert|never|avoid paying|don't|do not|will not|"
            r"does not|no need to|without|no fees?)\b(?! share this message)", s):
        return None

    amount = re.search(r"(?:\u20b9|\brs\.?|\binr)\s*[\d,]+", s)
    payment = re.search(r"\b(?:pay|deposit|transfer|send|remit|clear|buy|purchase)\b", s)
    selection = re.search(r"\b(?:job|posting|appointment|offer|joining|selected|merit list|vacancy)\b", s)
    if amount and selection and payment and re.search(
            r"joining (?:formalities )?charges?|security amount|seat reservation|"
            r"job offer reservation|job confirmation fee|uniform charges?", s):
        return "Payment demanded to secure a job or confirm an appointment"
    if amount and payment and re.search(r"visa|work permit|overseas|abroad", s) and re.search(
            r"reservation|guaranteed|whatsapp only|consultancy|agent's account", s):
        return "Overseas recruitment payment with an unverified booking or agent"
    if amount and re.search(r"\b(?:buy|purchase|subscribe|upgrade)\b", s) and re.search(
            r"forward|shortlist|recommend|submit", s) and re.search(
            r"your (?:profile|resume|cv)", s) and re.search(r"plan|premium|package|subscription", s):
        return "Buying a service is a condition for forwarding your application"
    if re.search(r"\b(?:interview|shortlist|screening)\b", s) and re.search(
            r"\b(?:aadhaar|aadhar|pan card)\b", s) and re.search(
            r"\b(?:bank account number|ifsc|bank details)\b", s) and re.search(
            r"\b(?:send|provide|submit|fill|share|enter|upload)\b", s):
        return "Identity and banking details requested at interview stage"
    if re.search(r"\b(?:usdt|crypto|bitcoin|btc)\b", s) and re.search(
            r"\b(?:your account|personal account|your bank|own account)\b", s) and re.search(
            r"\b(?:send|forward|transfer|remit)\b.{0,65}\bwallet\b", s):
        return "Personal account used to forward funds to a crypto wallet"
    if amount and re.search(r"investment of|invest (?:just |only )?|initial investment", s) and re.search(
            r"build your (?:own )?team|recruit others|downline", s) and re.search(
            r"\b(?:earn|income|commission|per month)\b", s):
        return "Upfront investment tied to earning by recruiting others"
    return None


def outreach_check(raw, text):
    previous, matches = india_outreach(raw, text)
    reason = india_risk(text)
    if reason:
        return max(.8, previous), matches + [reason]
    return previous, matches
