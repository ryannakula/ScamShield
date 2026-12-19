"""Paired comparisons at the deployed cutoff. Cache only model scores locally."""
import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from assemble import digest
from benchmark import metrics
from field_test import CUTOFF
from inference import booster, matrix, read
from lexical import predict, vectorize, split
from outreach import municipal_outreach, outreach_check, refine_outreach


def score(rows, cache):
    texts = [r[2] for r in rows]
    signature = digest(json.dumps([digest(t) for t in texts]))
    if cache.exists():
        saved = json.loads(cache.read_text())
        if saved["signature"] == signature:
            return np.array(saved["raw"])
    model, params = booster(), read("lexical.json")
    raw = []
    for start in range(0, len(texts), 512):
        batch = texts[start:start+512]
        raw.extend((.6*model.inplace_predict(matrix(batch))+.4*predict(vectorize(batch),params)).tolist())
    cache.write_text(json.dumps(dict(signature=signature,raw=raw)))
    return np.array(raw)


def compare(texts, labels, raw):
    prior_scores = [municipal_outreach(float(v),t) for t,v in zip(texts,raw)]
    old = np.array([v for v,_ in prior_scores])
    new = np.array([refine_outreach(*pair,t)[0] for pair,t in zip(prior_scores,texts)])
    before, after = old >= CUTOFF, new >= CUTOFF
    result = {name:metrics(labels, flags) for name,flags in [
        ("default",raw >= CUTOFF), ("before",before), ("after",after),
        ("added",after & ~before), ("removed",before & ~after)]}
    print(len(labels),result["before"],result["after"],flush=True)
    return result, new


def evaluate(rows, folder, name):
    labels = np.array([n in ("Puget Sound","Archived fraud","Ohio","Syracuse","Mount Holyoke","scam") for n,k,t in rows],dtype=int)
    return compare([t for _,_,t in rows],labels,score(rows,folder/(name+".scores")))[0]


def prior(folder):
    d = folder/"field7"
    texts,y,_,_,test = split(folder)
    raw = (.6*np.load(folder/"xgb.npy")+.4*np.load(folder/"lexical.npy"))[test]
    historical,scores = compare(texts[test],y[test],raw)
    curve = [metrics(y[test],scores >= i/100) for i in range(101)]
    scenarios = [json.loads(line) for line in (d/"jktest.jsonl").read_text(encoding="utf8").splitlines()]
    synthetic = [(s["verdict"],s["id"],s["message"]) for s in scenarios
                 if s["source"]=="synthetic_india" and s["verdict"] in ("legit","scam")]
    scenario = evaluate(synthetic,d,"synthetic")
    with ZipFile(d/"india.zip") as archive:
        stream = io.TextIOWrapper(archive.open("spam_ham_india.csv"),encoding="utf8",errors="replace")
        sms = [("spam",i,r["Msg"]) for i,r in enumerate(csv.DictReader(stream)) if i in (947,2103)]
    flags = [sum(fn(float(v),t)[0]>=CUTOFF for (_,_,t),v in zip(sms,score(sms,d/"sms.scores")))
             for fn in (municipal_outreach,outreach_check)]
    earlier = [r for file in ("retained","extra") for r in json.loads((folder/"field6"/(file+".json")).read_text()) if r[0]!="Hiring forum"]
    city = evaluate(earlier,d,"city")
    older = evaluate(json.loads((folder/"field5/retained.json").read_text()),d,"older")
    report = dict(historical=historical,curve=curve,earlier=city,older=older,synthetic=scenario,sms=flags,cutoff=CUTOFF)
    (d/"prior.json").write_text(json.dumps(report))


def fresh(folder):
    d = folder/"field7"
    rows = json.loads((d/"retained.json").read_text())
    result = evaluate(rows,d,"india")
    (d/"fresh.json").write_text(json.dumps(result))
    Path("india_manifest.json").write_text(json.dumps([[n,k,digest(t)[:32]] for n,k,t in rows],separators=(",",":")))


def publish(folder):
    d = folder/"field7"
    report = json.loads((d/"prior.json").read_text())
    report["fresh"] = json.loads((d/"fresh.json").read_text())
    Path("india_results.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    prior(folder)
    fresh(folder)
    publish(folder)
