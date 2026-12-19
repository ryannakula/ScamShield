"""Local-only comparison using archived municipal and hiring messages."""
import csv
import io
import json
import re
import sys
from pathlib import Path
from zipfile import ZipFile
from urllib.request import urlopen

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from assemble import BOARDS, NEW, alerts, arizona, collect, load, clean, fetch, plain

CITY = {0:"anandaramg/nyc-jobs-openings-2022",1:"anoopjohny/jobs-nyc-dataset",
        3:"haseebkn/nyc-fresh-jobs-postings",4:"new-york-city/new-york-city-current-job-postings",
        12:"halitvural/new-york-jobs",16:"anoopjohny/new-york-city-job-dataset"}
START = {1353:"Dear Students",1226:"Join Direct",1156:"Good day",1150:"Dear Faculty",
         1097:"To whom",1078:"Urgently",947:"We provide",814:"I am sharing",
         761:"I am sharing",614:"I am sharing",502:"I am sharing",470:"Company name"}


def candidates(d, extra=False):
    feed = fetch(d/"puget","https://blogs.pugetsound.edu/infosec/wp-json/wp/v2/posts?search=job&per_page=100")
    for item in json.loads(feed):
        key = item["id"]
        if not extra and key in START:
            body = plain(item["content"]["rendered"]).split("Text of Phishing Message")[-1]
            yield "Puget Sound",str(key),clean(body[body.index(START[key]):])
    seen = set()
    for index, slug in CITY.items():
        path = d/f"city{index}.zip"
        if not path.exists():
            with urlopen("https://www.kaggle.com/api/v1/datasets/download/"+slug,timeout=60) as response:
                path.write_bytes(response.read())
        with ZipFile(path) as archive:
            data = archive.read(next(f for f in archive.namelist() if f.endswith(".csv")))
        for job in csv.DictReader(io.StringIO(data.decode("utf-8-sig",errors="replace"))):
            key = job["Job ID"]
            if key not in seen:
                seen.add(key)
                if (index in (12,16)) == extra:
                    yield "NYC",key,clean(plain(job["Job Description"] or ""))
    if extra:
        return
    for key in json.loads(Path("hiring_threads.json").read_text()):
        page = fetch(d/("hn"+key),"https://hn.algolia.com/api/v1/items/"+key)
        for post in json.loads(page)["children"]:
            t = clean(plain(post.get("text") or ""))
            if re.search(r"\b(?:hiring|engineers?|developer|apply|jobs|positions|looking for)\b",t,re.I):
                yield "Hiring forum",str(post["id"]),t


def run(folder, extra=False):
    d = folder/"field6"
    d.mkdir(exist_ok=True)
    old = list(load(folder/"emscad.zip")[0])
    for file in ("external.json","large/retained.json","next/retained.json","field4/retained.json","field5/retained.json"):
        old.extend(t for _,_,t in json.loads((folder/file).read_text()))
    old.extend(t for _,t in list(arizona(folder))+list(alerts(folder)))
    for n in BOARDS+NEW:
        old.extend(t for _,t in collect(folder,n))
    if extra:
        old.extend(t for _,_,t in json.loads((d/"retained.json").read_text()))
    rows = [r for r in candidates(d,extra) if len(r[2].split()) >= 25]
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
    output = "extra.json" if extra else "retained.json"
    (d/output).write_text(json.dumps(result))
    from collections import Counter
    print(len(result),Counter(n for n,k,t in result))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
    run(Path(sys.argv[1]), extra=True)
