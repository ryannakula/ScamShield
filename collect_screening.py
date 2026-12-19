"""Build an external comparison from archived messages and public job feeds."""
import json
import re
import sys
from pathlib import Path

from assemble import clean, digest, fetch, plain
from collect_field import recruiting
import html
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from assemble import BOARDS, NEW, alerts, arizona, collect, load

CONFIG = json.loads(Path("screening_sources.json").read_text())


def reports(d):
    for key, url in CONFIG["oh"].items():
        page = fetch(d/("oh"+key), url)
        s = plain(page.split("<main")[-1].split("</main>")[0])
        if "Confirmed Phish" not in s:
            continue
        t = clean(re.sub(r"\[redacted[^\]]*\]", " ", s.partition("Body of Message")[2].split(" Tags ")[0], flags=re.I))
        if len(t.split()) >= 25:
            yield "Ohio", key, t
    for key, url in CONFIG["mount"].items():
        page = fetch(d/("mount"+key), url)
        s = plain(page.split("<main")[-1].split("</main>")[0])
        if key == "16":
            s = s.partition("Example of one of the initial messages")[2].split("Example of escalation")[0]
        else:
            s = re.split(r"\bMessage:? ", s, maxsplit=1)[-1]
        t = clean(s.split(" Tagged Phish Bowl")[0].split(" Why do we think")[0])
        if "Send Details" in t:
            raise ValueError("Article markup changed")
        if len(t.split()) >= 25:
            yield "Mount Holyoke", key, t


def candidates(d):
    yield from reports(d)
    page = fetch(d/"syr", "https://its.syr.edu/phishbowl/")
    quotes = re.findall(r"<blockquote[^>]*>(.*?)</blockquote>",page,re.S)
    for i in CONFIG["syr"]:
        t = clean(plain(re.sub(r"<h3.*?</h3>", " ", quotes[i],flags=re.S)))
        if len(t.split()) >= 25:
            yield "Syracuse", str(i), t
    for n,k,t in recruiting(d,CONFIG):
        if re.search(r"\b(?:i am|i'm|my name|we are|we're|our (?:lab|team|company)|i would|i was|please (?:send|share|forward|circulate)|interested in hiring)\b",t,re.I):
            yield n,k,t
    for name in CONFIG["boards"]:
        page = fetch(d/(name+".json"), f"https://boards-api.greenhouse.io/v1/boards/{name}/jobs?content=true")
        for job in sorted(json.loads(page)["jobs"],key=lambda j:digest(str(j["id"])))[:500]:
            message = clean(plain(html.unescape(job["content"])))
            if len(message.split()) >= 25:
                yield name,str(job["id"]),message
    city = fetch(d/"nyc", "https://data.cityofnewyork.us/resource/kpav-sd4t.json?$limit=15000")
    for job in sorted(json.loads(city),key=lambda r:r["job_id"]):
        t = clean(plain(job.get("job_description","")))
        if len(t.split()) >= 25:
            yield "NYC",job["job_id"],t


def run(folder):
    d = folder/"field5"
    d.mkdir(exist_ok=True)
    old = list(load(folder/"emscad.zip")[0])
    for file in ("external.json","large/retained.json","next/retained.json","field4/retained.json"):
        old.extend(t for _,_,t in json.loads((folder/file).read_text()))
    old.extend(t for _,t in list(arizona(folder))+list(alerts(folder)))
    for n in BOARDS+NEW:
        old.extend(t for _,t in collect(folder,n))
    rows = list(candidates(d))
    vector = HashingVectorizer(n_features=2**20,ngram_range=(3,3),binary=True,alternate_sign=False,dtype=np.float32)
    print(len(rows),flush=True)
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
