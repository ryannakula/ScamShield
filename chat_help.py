"""Guided chat with local answers and ScamShield's live Outreach classifier."""
import re

REPORT = ("If you lost money to online fraud in India, call **1930** or report immediately at "
          "[cybercrime.gov.in](https://cybercrime.gov.in/). Contact your bank through its official "
          "channel. Keep the messages and payment reference for your report. "
          "[Reporting guidance](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2307871&lang=2&reg=48&v=9)")
VERIFY = ("Look up the employer independently. Find the role on its careers site and contact the "
          "company using details from that site to confirm the recruiter and job ID. "
          "I can't verify a profile, company or link directly.")
HELP = ("I can help with recruiter messages, suspicious fees, reporting fraud and ScamShield scores. "
        "To screen a message, type **Check:** followed by the offer with private details removed.")
SCORE = ("The cutoff is the point where ScamShield asks for human review. A score of 0.8 "
         "doesn't mean an 80% chance of fraud. A low score does not prove the job is genuine.")
SECRETS = ("Do not share an OTP, password or UPI PIN with a recruiter. If you already shared one, "
           "contact your bank immediately through its official channel. "
           "[RBI fraud awareness guide](https://www.rbi.org.in/commonman/Upload/english/Content/PDFs/English%20BEAWARE.pdf)")
LOSS = re.compile(r"\b(?:i(?:'ve)? (?:already )?(?:paid|sent money|transferred|lost money|got scammed)|"
                  r"money (?:gone|lost|debited)|paise (?:bhej|de diye)|1930|report (?:a |this |the )?(?:fraud|scam|it)|cybercrime)\b")


def redact(text):
    text = re.sub(r"https?://\S+|www\.\S+|\S+@\S+", "[link or ID removed]", text, flags=re.I)
    text = re.sub(r"\b(?:otp|pin|password)\s*(?:is|:|=)?\s*\d{4,8}\b", "[code removed]", text, flags=re.I)
    return re.sub(r"\+?\d(?:[ .()-]*\d){8,}", "[number removed]", text)


def explain(result):
    if not result:
        return "I don't have a result yet. " + HELP
    decision = "Flagged for review" if result["review"] else "Below review threshold"
    reason = result["cues"] or "No separate Outreach cue matched. The model score determined the result."
    return (f"**{decision}** · {result['method']} scored {result['score']:.3f} "
            f"against a cutoff of {result['cutoff']:.3f}.\n\n{reason}\n\n{SCORE}")


def reply(question, classify, last=None, current=None):
    """Return display text, response and the most recent score, without storing raw offers."""
    text = question.strip()
    q = " ".join(text.lower().replace("\u2019", "'").split())
    shown = redact(text)
    if LOSS.search(q) or re.search(r"\b(?:report|complaint|helpline|scammed)\b", q):
        return "Reporting suspected fraud", REPORT, last
    if "[code removed]" in shown or re.search(r"\b(?:otp|pin|password)\b", q):
        return "Account safety question", SECRETS, last
    if q.startswith(("check:", "scan:", "analyse:", "analyze:")):
        offer = text.split(":",1)[1].strip()
        if len(offer.split()) < 4 or not re.search("[a-zA-Z]", offer):
            return "Check a message", "Please include a longer offer in English or Hinglish after **Check:**.", last
        result = classify(offer)
        return "Check my recruiter message", explain(result) + "\n\n" + VERIFY, result
    if q in ("explain my review", "explain my posting"):
        return shown, explain(current), current or last
    if (q.rstrip("?!.") in ("why", "explain", "why so") or re.search(r"\b(?:flagged|result|my score|explain this)\b", q)) and (last or current):
        return shown, explain(last or current), last or current
    if re.search(r"\b(?:score|cutoff|threshold|probability|flagged)\b", q):
        answer = SCORE
    elif re.search(r"\b(?:fees?|deposit|pay|payment|upi|money|paisa|paise|refundable|charges?)\b", q):
        answer = ("Pause before paying a recruiter to secure an interview or job. A promise of a refund "
                  "isn't proof. Check any stated fee in the official vacancy notice. " + VERIFY)
    elif re.search(r"\b(?:aadhaar|aadhar|pan|documents?|ifsc|bank|personal details)\b", q):
        answer = ("A request for identity and bank details just to get an interview is a warning sign. "
                  "Keep documents out of this chat. " + VERIFY)
    elif re.search(r"\b(?:whatsapp|telegram|tasks?|ratings?|likes?|part.time)\b", q):
        answer = ("A chat invitation alone is inconclusive. Watch for small payouts for likes or reviews "
                  "followed by a request to deposit money. See **India scam guide** for reported examples. " + VERIFY)
    elif re.search(r"\b(?:linkedin|verify|genuine|legit|real|fake|safe|recruiter|trust|next|reply)\b", q):
        answer = VERIFY + " " + HELP
    elif re.search(r"\b(?:batch|csv|upload)\b", q):
        answer = "Open **Batch review**. Upload a UTF-8 CSV under 2 MB with one column named **text** and up to 250 messages. Quote any messages containing commas."
    elif re.search(r"\b(?:model|shap|outreach|distilbert|xgboost|how does)\b", q):
        answer = ("Use **Outreach check** for direct messages. It combines XGBoost, full-text features and warning "
                  "rules. Use **Tree + full text** for job listings. TreeSHAP explains only the XGBoost part.")
    elif re.search(r"\b(?:privacy|stored|store|save|private)\b", q):
        answer = ("The Streamlit server processes your input. This chat keeps up to eight exchanges in "
                  "session memory. Use **Clear chat** to remove them. Do not send confidential details.")
    elif re.search(r"\b(?:how to use|how do i use|what is scamshield|how can i check|how to check)\b", q):
        answer = ("Use **Review a posting** for a job description. For a direct message, select **Outreach check** "
                  "or type **Check:** here followed by the redacted text. Then ask **Why?** about the result.")
    elif re.search(r"\b(?:hi|hello|hey|help|namaste|start)\b", q):
        answer = "Hi! " + HELP
    else:
        answer = "I'm not sure how to answer that. " + HELP
    return shown, answer, last
