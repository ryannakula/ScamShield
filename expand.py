"""Build a separate holdout from Brown Phish Bowl and additional employers."""
import html
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from assemble import fetch, digest, clean, plain, load, alerts, arizona, collect, BOARDS, NEW

EMPLOYERS = "canonical chime cockroachlabs elastic epicgames flexport grafanalabs intercom lyft mixpanel mongodb pinterest roblox samsara spacex squarespace toast twilio verkada waymo".split()


def brown(d):
    for slug in json.loads(Path("brown_sources.json").read_text()):
        if slug == "assistants-payroll-request":  # bank change, no job offer
            continue
        source = fetch(d/slug, "https://it.brown.edu/phish-bowl-alerts/"+slug)
        label = "Brown" if "Phishing Email" in source else "Brown legitimate"
        if label != "Brown" and "Legitimate Email" not in source:
            continue
        body = source.partition('flex-body">')[2].split("<!--")[0]
        lines = html.unescape(re.sub("<[^>]*>", "\n", body)).splitlines()
        text = []
        for line in lines:
            line = " ".join(line.split())
            if re.match(r"(?:received:|return-path:|x-|delivered-to:|message-id:|authentication-results:|raw headers|headers:)",line,re.I):
                break
            if re.match(r"(?:from:|date:|subject:|to:|cc:|sent:|reply-to:|sender:|attachment:|see |external email|warning:|caution:|note:|reply to:|[=_*-]{3})",line,re.I):
                continue
            text.append(line)
        message = clean(re.sub(r"\S{200,}"," ", " ".join(text)))
        if len(message.split()) >= 25 and not re.search(r"phish|scam|red flag|spoof|redacted|legitimate email|fraudulent|suspicious|message headers|spam alert|content-type:",message,re.I):
            yield label,slug,message


def candidates(d):
    yield from brown(d)
    for name in EMPLOYERS:
        data = fetch(d/(name+".json"), f"https://boards-api.greenhouse.io/v1/boards/{name}/jobs?content=true")
        for job in sorted(json.loads(data)["jobs"],key=lambda j:digest(str(j["id"])))[:500]:
            message = clean(plain(html.unescape(job["content"])))
            if len(message.split()) >= 25:
                yield name,str(job["id"]),message


def run(folder):
    d = folder/"next"
    d.mkdir(exist_ok=True)
    old = list(load(folder/"emscad.zip")[0])
    for file in ("external.json","large/retained.json"):
        old.extend(t for _,_,t in json.loads((folder/file).read_text()))
    old.extend(t for _,t in list(arizona(folder))+list(alerts(folder)))
    for n in BOARDS+NEW:
        old.extend(t for _,t in collect(folder,n))
    rows = list(candidates(d))
    vector = HashingVectorizer(n_features=2**20,ngram_range=(3,3),binary=True,alternate_sign=False,dtype=np.float32)
    ref = vector.transform(old).T.tocsr()
    x = vector.transform(t for _,_,t in rows)
    kept = []
    for i in range(0,len(rows),128):
        block = x[i:i+128]
        prev = (block@ref).max(axis=1).toarray().ravel()
        sim = (block@x.T).toarray()
        for j,v in enumerate(prev):
            if v < .62 and (not kept or sim[j,kept].max() < .62):
                kept.append(i+j)
    result = [rows[i] for i in kept]
    (d/"retained.json").write_text(json.dumps(result))
    from collections import Counter
    print(len(result),Counter(n for n,k,t in result))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
