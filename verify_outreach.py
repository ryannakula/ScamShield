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
