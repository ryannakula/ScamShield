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
