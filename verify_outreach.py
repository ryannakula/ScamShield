import json
from pathlib import Path
from outreach import evidence, guarded

report = json.loads(Path("followup.json").read_text())
assert len(report["manifest"]) == len(set(r[2] for r in report["manifest"])) == 221
for version in ("before", "after"):
    m = report["fresh"][version]
    assert m["tp"] + m["fn"] == 13 and m["fp"] + m["tn"] == 208
assert guarded(.1, evidence("Earn $500 weekly as a personal assistant. Reply with your full name.")) == .8
for text in ["We will never ask for bank details or ask you to deposit a check.",
             "Call our cell phone number.", "Remote work with a competitive salary."]:
    assert guarded(.1, evidence(text)) == .1
assert guarded(.45, ([], True)) < report["cutoff"]
assert guarded(.6, ([], True)) == .6
print("Outreach regressions and 221 distinct text hashes verified")

from outreach import outreach_check
from batch_review import screen
from inference import booster

audit = json.loads(Path("outreach_results.json").read_text())
manifest = json.loads(Path("outreach_manifest.json").read_text())
assert len(manifest) == len({row[2] for row in manifest}) == 1493
assert len(audit["curve"]) == 101
for name in ("fresh","historical"):
    group = audit[name]
    assert group["removed"]["tp"] == group["added"]["fp"] == 0
    assert group["after"]["fp"] == group["before"]["fp"]
assert audit["fresh"]["after"]["tp"] == 31
assert audit["fresh"]["before"]["tp"] == 30
assert audit["fresh"]["after"]["fp"] == 0
for msg in ["We offer you the opportunity to study during your internship.",
            "Beware of messages saying you have been selected for remote work.",
            "Remote analyst position with health insurance."]:
    assert outreach_check(.1,msg)[0] == .1
msg = "You have been shortlisted for a remote assistant position."
assert outreach_check(.1,msg)[0] == .8
tree = booster()
rows, data = screen(('text\n'+msg+'\n"Analyst, Python developer"').encode(),tree,True,audit["cutoff"])
assert len(rows) == 2 and rows[0]["review"] and msg not in data
assert not screen(b"text\nAnalyst",tree,False,audit["cutoff"])[0][0]["cues"]
for bad in (b"wrong\ntext", b"text\n", b"text\nabc,def", b"text\n"+b"x\n"*251):
    try:
        screen(bad,tree,True,audit["cutoff"])
    except ValueError:
        continue
    raise AssertionError("Malformed CSV accepted")
print("Outreach v2, 1493 hashes, CSV screening and export passed")

expanded = json.loads(Path("expanded_results.json").read_text())
new_rows = json.loads(Path("expanded_manifest.json").read_text())
hashes = {r[2] for r in new_rows}
assert len(new_rows) == len(hashes) > len(manifest)
assert not hashes.intersection(r[2] for r in manifest)
for name in ("fresh","earlier","historical"):
    group = expanded[name]
    assert group["added"]["fp"] == group["removed"]["tp"] == 0
    assert group["before"]["fp"] == group["after"]["fp"]
assert expanded["earlier"]["added"]["tp"] == 6
for msg in [
    "Remote research assistants get paid weekly. Contact us by text message.",
    "Remote research associate, weekly salary. Submit your student ID.",
    "Dear students, remote research assistants get paid weekly. Click here to apply.",
    "New hire onboarding task. Check pricing for office supplies within the hour.",
]:
    assert outreach_check(.1,msg)[0] == .8
for msg in [
    "Remote research assistants get paid weekly. Apply on our careers website.",
    "We never request your student ID. Remote research assistants get paid weekly.",
    "Check pricing for office supplies within the hour.",
    "Remote research assistants can ask questions by text message.",
]:
    assert outreach_check(.1,msg)[0] == .1
print("Expanded paired comparison and cue combinations passed")

latest = json.loads(Path("field4_results.json").read_text())
sample = json.loads(Path("field4_manifest.json").read_text())
ids = {r[2] for r in sample}
assert len(ids) == len(sample) == 3593
assert not ids.intersection(hashes | {r[2] for r in manifest})
assert latest["sources"]["MIT recruiting"] == [42,0,0,0]
for name in ("fresh","historical","earlier"):
    group = latest[name]
    assert group["added"]["fp"] == group["removed"]["tp"] == 0
    assert group["before"]["fp"] == group["after"]["fp"] == group["locked"]["fp"]
assert latest["earlier"]["added"]["tp"] == 9
assert latest["fresh"]["locked"]["tp"] == 15
assert latest["fresh"]["after"]["tp"] == 16
for msg in [
    "Submit your state ID and SSN via email.",
    "Dear beneficiary, to proceed with this job offer kindly apply here.",
    "For your interview, reply with your Teams ID. Your accreditation code is SAMPLE.",
    "Submit your full name and year of study to receive the job description.",
    "The attached paycheck covers office equipment. Make a mobile deposit.",
    "Personal assistant needed for only 2 hours. Earn $350. Follow this link."
]:
    assert outreach_check(.1,msg)[0] == .8, msg
for msg in [
    "We reviewed your resume and would like to schedule a Teams interview.",
    "I found your resume through the university. Please get back to me.",
    "We never send an attached paycheck for office supplies for mobile deposit.",
    "The attached PDF explains the mobile deposit policy.",
    "Our internship provides a weekly stipend."
]:
    assert outreach_check(.1,msg)[0] == .1, msg
print("Recruiting mail, prior misses and false-alarm regressions passed")

screening = json.loads(Path("screening_results.json").read_text())
entries = json.loads(Path("screening_manifest.json").read_text())
new_hashes = {row[2] for row in entries}
assert len(new_hashes) == len(entries) == 5209
assert new_hashes.isdisjoint(ids | hashes | {row[2] for row in manifest})
assert screening["sources"]["MIT recruiting"] == [191, 0, 6, 6]
for sample_name in ("fresh", "earlier", "historical"):
    group = screening[sample_name]
    assert group["added"]["fp"] == group["removed"]["tp"] == 0
assert screening["earlier"]["added"]["tp"] == 5
assert screening["fresh"]["after"]["tp"] == 21
assert screening["fresh"]["after"]["fp"] == 66
for message in [
    "Do you have time to tutor my daughter? What is your hourly rate?",
    "Never send your passport and date of birth by email.",
    "Please check the tutoring schedule for next week.",
]:
    assert outreach_check(.1, message)[0] == .1
assert outreach_check(.1, "Send your passport and date of birth by email.")[0] == .8
print("Verified 5209 hashes, paired decisions and recruiting email counts")

municipal = json.loads(Path("municipal_results.json").read_text())
records = json.loads(Path("municipal_manifest.json").read_text())
record_ids = {h for _, _, h in records}
assert len(records) == len(record_ids)
assert record_ids.isdisjoint(new_hashes | ids | hashes)
assert municipal["earlier"]["after"]["tp"] == 27
assert municipal["earlier"]["removed"]["fp"] == 40
for sample in ("earlier","fresh","historical"):
    result = municipal[sample]
    assert result["removed"]["tp"] == result["added"]["fp"] == 0
assert municipal["sources"]["NYC"][0] > 5209
assert municipal["fresh"]["after"]["fp"] < municipal["fresh"]["before"]["fp"]
assert municipal["fresh"]["after"]["fp"] == municipal["sources"]["NYC"][3]
vacancy = "The department of public works is responsible for road repairs. " + (
    "The engineer prepares reports and manages maintenance schedules. " * 20)
assert outreach_check(0.5, vacancy)[0] < municipal["cutoff"]
for request in ["Apply using the link below.", "Send your passport.", "Pay a processing fee."]:
    assert outreach_check(0.5, vacancy + request)[0] >= municipal["cutoff"]
assert outreach_check(.1, "Earn $450 weekly. Copy this URL into your browser address bar.")[0] >= .8
assert outreach_check(.1, "Beware of offers to earn $450 weekly. Paste a link into the address bar.")[0] < .8
print("Municipal screen, hiring sample and historical safeguards verified")

india = json.loads(Path("india_results.json").read_text())
manifest = json.loads(Path("india_manifest.json").read_text())
assert len(manifest) == len(set(h for _,_,h in manifest)) == 10497
assert india["earlier"]["after"]["fp"] == 83
assert india["older"]["after"]["tp"] > india["older"]["before"]["tp"]
for group in ("historical", "earlier", "older", "fresh", "synthetic"):
    results = india[group]
    assert results["removed"]["tp"] == 0, group
    assert results["after"]["fp"] <= results["before"]["fp"], group
for msg in [
    "Ghar se kaam karein. Roz \u20b93,000 kamaiye. WhatsApp par join karo.",
    "For your job interview pay a registration fee via UPI.",
    "Job pakki, bina interview, Rs 25000 dena hai.",
]:
    assert outreach_check(.1, msg)[0] >= .8, msg
for msg in ["Salary INR 80000 per month. Apply via careers portal.",
            "Never pay a registration fee via UPI for any job.",
            "Our hiring team uses WhatsApp to schedule interviews."]:
    assert outreach_check(.1, msg)[0] == .1, msg
print("India samples, prior detections and fee safeguards verified")

from outreach import india_risk
audit = json.loads(Path("recruiter_results.json").read_text())
assert sum(audit["before_misses"].values()) == 80
assert audit["after"]["fn"] == 0
for pair in (audit,audit["stress"]):
    assert pair["after"]["tp"] > pair["before"]["tp"]
    assert pair["after"]["fp"] == pair["before"]["fp"]
assert audit["public"]["added"] == 0
assert all(group["new_rule_matches"] == 0 for group in audit["replay"].values())
assert india_risk("To confirm the posting, deposit a security amount of Rs 4000.")
assert india_risk("Submit Aadhaar and IFSC for your interview.")
for text in ("Never submit Aadhaar and IFSC for an interview.",
             "Submit your CV for an interview. Payroll collects bank details after joining.",
             "Our overseas team will pay your visa expenses.",
             "We build crypto wallet software. Send a CV to our hiring team."):
    assert not india_risk(text), text
print("Recruiter comparisons and identity safeguards passed")
