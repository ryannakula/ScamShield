"""Collect public recruiting messages for India-based roles. No private inboxes."""
import json
import re
import sys
from pathlib import Path

from sklearn.feature_extraction.text import HashingVectorizer
from assemble import clean, plain, fetch, digest

LOCATION = re.compile(r"\b(?:india|bangalore|bengaluru|hyderabad|mumbai|delhi|gurgaon|gurugram|"
                      r"noida|pune|chennai|kolkata|ahmedabad|kochi|jaipur|chandigarh)\b", re.I)


def collect(folder):
    d = folder/"field8"
    d.mkdir(exist_ok=True)
    rows = []
    for key in json.loads(Path("india_threads.json").read_text()):
        page = fetch(d/("hn"+key), "https://hn.algolia.com/api/v1/items/"+key)
        for post in json.loads(page)["children"]:
            text = clean(plain(post.get("text") or ""))
            if (len(text.split()) >= 20 and LOCATION.search(text[:180])
                    and re.search(r"\b(?:hiring|looking for|positions?|apply|openings?|engineers?|developers?)\b", text, re.I)):
                rows.append(("Public recruiting", str(post["id"]), text))
    old = [t for n,k,t in json.loads((folder/"field6/retained.json").read_text()) if n=="Hiring forum"]
    vec = HashingVectorizer(n_features=2**20, ngram_range=(3,3), binary=True, alternate_sign=False)
    matrix = vec.transform(old + [t for _,_,t in rows])
    kept = list(range(len(old)))
    out = []
    sim = (matrix[len(old):] @ matrix.T).toarray()
    for i,row in enumerate(rows):
        if sim[i,kept].max() < .62:
            kept.append(len(old)+i)
            out.append(row)
    (d/"public.json").write_text(json.dumps(out))
    print(len(rows),len(out))
    Path("recruiter_manifest.json").write_text(json.dumps(
        [[key,digest(t)] for _,key,t in out],indent=2))


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
