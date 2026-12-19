"""India-focused posting sample, archived recruitment fraud and supplemental scenarios."""
import csv
import html
import io
import json
import re
import sys
from pathlib import Path
from zipfile import ZipFile
from urllib.request import urlopen

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from assemble import BOARDS, NEW, alerts, arizona, collect, load, clean, digest, plain

DATASETS = {
    "nauk.zip": "promptcloud/naukri-job-listings-2020",
    "mail.zip": "amineipad/phishingemaildataset",
    "india.zip": "junioralive/india-spam-sms-classification",
}
OFFERS = {1120,1339,1385,1431,1476,1769,1783,1994,1997,2141,2355,2463,2523,
          2794,2895,3007,3008,3042,3045,3059,3099,3123,3286,3295}


def download(d):
    urls = {k:"https://www.kaggle.com/api/v1/datasets/download/"+v for k,v in DATASETS.items()}
    urls["jktest.jsonl"] = "https://huggingface.co/datasets/srujansrutha/jobkavach-india-job-scams/resolve/main/test.jsonl"
    for name,url in urls.items():
        if not (d/name).exists():
            with urlopen(url,timeout=180) as response:
                (d/name).write_bytes(response.read())


def candidates(d):
    download(d)
    csv.field_size_limit(10000000)
    with ZipFile(d/"mail.zip") as archive:
        stream = archive.open("Phishing-Email-Dataset-main/Nigerian_Fraud.csv")
        for i,row in enumerate(csv.DictReader(io.TextIOWrapper(stream,encoding="utf8",errors="replace"))):
            if i in OFFERS and row["label"]=="1":
                yield "Archived fraud",str(i),clean(plain(row["body"]))
    with ZipFile(d/"nauk.zip") as archive:
        jobs = []
        for line in archive.open(archive.namelist()[0]):
            r = json.loads(line)
            if r.get("country") == "India" and r.get("job_description"):
                jobs.append(("Naukri",r["uniq_id"],clean(plain(html.unescape(r["job_description"])))))
        yield from sorted(jobs,key=lambda r:digest(r[1]))[:12500]


def run(folder):
    d = folder/"field7"
    d.mkdir(exist_ok=True)
    old = list(load(folder/"emscad.zip")[0])
    for file in ("external.json","large/retained.json","next/retained.json","field4/retained.json","field5/retained.json","field6/retained.json","field6/extra.json"):
        old.extend(t for _,_,t in json.loads((folder/file).read_text()))
    old.extend(t for _,t in list(arizona(folder))+list(alerts(folder)))
    for n in BOARDS+NEW:
        old.extend(t for _,t in collect(folder,n))
    rows = [r for r in candidates(d) if len(r[2].split())>=25]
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
