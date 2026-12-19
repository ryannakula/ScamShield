"""Paired audit for additive outreach rules. Old decisions stay fixed unless a new cue fires."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from audit_india import score
from benchmark import metrics
from field_test import CUTOFF
from lexical import split
from outreach import india_outreach, india_risk, outreach_check


def audit(folder):
    d = folder/"field7"
    dest = folder/"field8"
    prior = json.loads(Path("india_results.json").read_text())
    report = {}
    rows = [r for r in map(json.loads,(d/"jktest.jsonl").read_text(encoding="utf8").splitlines())
            if r["source"]=="synthetic_india" and r["verdict"] in ("legit","scam")]
    tests = [(r["verdict"],r["id"],r["message"]) for r in rows]
    raw = score(tests,d/"synthetic.scores")
    y = np.array([r["verdict"]=="scam" for r in rows],dtype=int)
    for key,fn in (("before",india_outreach),("after",outreach_check)):
        pred = np.array([fn(float(v),t)[0]>=CUTOFF for (_,_,t),v in zip(tests,raw)])
        report[key] = metrics(y,pred)
        report[key+"_misses"] = dict(Counter(r["archetype"] for r,f in zip(rows,pred)
                                            if not f and r["verdict"]=="scam"))
    assert report["before"] == prior["synthetic"]["after"]
    print(report,flush=True)
    # No trigger means the old score and decision are returned unchanged.
    checks = {}
    def verify(name,texts):
        triggers = sum(india_risk(t) is not None for t in texts)
        checks[name] = {"size":len(texts),"new_rule_matches":triggers}
        assert triggers == 0, (name,triggers)
    for name,file in (("Naukri and fraud archive","field7/retained"),
                      ("Earlier mail and jobs","field5/retained")):
        verify(name,[t for _,_,t in json.loads((folder/(file+".json")).read_text())])
    verify("NYC and Puget Sound",[t for file in ("retained","extra")
           for n,k,t in json.loads((folder/"field6"/(file+".json")).read_text()) if n!="Hiring forum"])
    texts,_,_,_,test = split(folder)
    verify("EMSCAD",texts[test])
    report["replay"] = checks
    public = json.loads((dest/"public.json").read_text())
    raw = score(public,dest/"public.scores")
    flags = [[fn(float(v),t)[0]>=CUTOFF for (_,_,t),v in zip(public,raw)]
             for fn in (india_outreach,outreach_check)]
    report["public"] = dict(total=len(public),before=sum(flags[0]),after=sum(flags[1]),
                            added=sum(b and not a for a,b in zip(*flags)))
    print(checks,report["public"],flush=True)
    # This split informed earlier development. Use only as a diversity check.
    from assemble import fetch
    data = fetch(d/"jktrain_raw.jsonl", "https://huggingface.co/datasets/srujansrutha/jobkavach-india-job-scams/resolve/2a69fcce49800cf30062b9d4a10ddd44bc2dcd8d/train_raw.jsonl")
    more = [(r["verdict"],str(i),r["message"]) for i,r in enumerate(map(json.loads,data.splitlines()))
            if r["source"]=="synthetic_india" and r["verdict"] in ("legit","scam")]
    raw = score(more,dest/"more.scores")
    labels = np.array([n=="scam" for n,_,_ in more],dtype=int)
    report["stress"] = {}
    for key,fn in (("before",india_outreach),("after",outreach_check)):
        pred = np.array([fn(float(v),t)[0]>=CUTOFF for (_,_,t),v in zip(more,raw)])
        report["stress"][key] = metrics(labels,pred)
    print(report["stress"],flush=True)
    Path("recruiter_results.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
