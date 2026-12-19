"""Compare Outreach releases on archived LinkedIn India job descriptions."""
import csv
import io
import json
import sys
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from sklearn.feature_extraction.text import HashingVectorizer
from assemble import clean, digest, plain
from audit_india import score
from field_test import CUTOFF
from outreach import india_outreach, outreach_check

URL = "https://www.kaggle.com/api/v1/datasets/download/michellemiranda/linkedin-jobs-dataset-for-india"


def run(folder):
    d = folder/"field8"
    path = d/"linkedin.zip"
    if not path.exists():
        with urlopen(URL,timeout=60) as response:
            path.write_bytes(response.read())
    with ZipFile(path) as archive:
        f = io.TextIOWrapper(archive.open("LinkedIn_Jobs_Data_India.csv"),encoding="utf8")
        rows = [("LinkedIn",r["id"],clean(plain(r["description"]))) for r in csv.DictReader(f)]
    prior = [t for file in ("field7/retained","field8/public")
             for _,_,t in json.loads((folder/(file+".json")).read_text())]
    vector = HashingVectorizer(n_features=2**20,ngram_range=(3,3),binary=True,alternate_sign=False)
    candidates = [r for r in rows if len(r[2].split())>=25]
    x = vector.transform(t for _,_,t in candidates)
    prev = vector.transform(prior).T.tocsr()
    keep = []
    for i in range(0,len(candidates),64):
        block = x[i:i+64]
        overlap = (block@prev).max(axis=1).toarray().ravel()
        sim = (block@x.T).toarray()
        for j,v in enumerate(overlap):
            if v < .62 and (not keep or sim[j,keep].max()<.62):
                keep.append(i+j)
    sample = [candidates[i] for i in keep]
    print(len(rows),len(sample),flush=True)
    raw = score(sample,d/"linkedin.scores")
    flags = [[fn(float(v),t)[0]>=CUTOFF for (_,_,t),v in zip(sample,raw)]
             for fn in (india_outreach,outreach_check)]
    result = dict(source_rows=len(rows),total=len(sample),before=sum(flags[0]),after=sum(flags[1]),
                  added=sum(b and not a for a,b in zip(*flags)))
    print(result)
    Path("linkedin_results.json").write_text(json.dumps(result,indent=2))
    Path("linkedin_manifest.json").write_text(json.dumps([[k,digest(t)] for _,k,t in sample]))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
