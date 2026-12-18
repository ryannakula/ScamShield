"""Local-only assembly. Copy the prior audit snapshots before rebuilding."""
import json
from pathlib import Path
import re
import sys
from hashlib import sha256
from urllib.request import urlopen

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from benchmark import load
from external_data import plain, collect
from followup import NEW, alerts
from field_test import arizona, BOARDS

BOARDS_NEW = "discord reddit stripe airbnb gitlab cloudflare datadog okta affirm khanacademy asana instacart dropbox coinbase faire brex scaleai".split()
# Offsets within normalized main content. Exclude editorial commentary.
RANGES = {0:(371,717),8:(579,1050),9:(592,1196),10:(493,1851),11:(340,1162),
          12:(354,986),13:(320,1408),14:(265,1168),15:(352,1225),16:(530,1610),
          17:(295,1070),18:(391,2579),19:(359,1128),20:(475,1799),21:(439,2072),
          22:(2331,3042),23:(2859,4157),24:(2190,3150),25:(2259,2739),
          26:(1880,2922),27:(1912,3498)}
QUERIES = "work remote part research intern position vacancy paid recruit weekly earn hiring flexible income".split()


def digest(s):
    return sha256(s.encode()).hexdigest()


def fetch(p,url):
    if not p.exists():
        with urlopen(url,timeout=35) as response:
            p.write_bytes(response.read())
    return p.read_text(encoding="utf8")


def clean(s):
    return " ".join(re.sub(r"\S+@\S+|https?://\S+|<[^>]{0,80}>|\[[^\]]{0,60}\]|\*{2,}"," ",s).split())


def examples(d):
    urls=json.loads(Path("sources_ucla.json").read_text())
    for i,(start,end) in RANGES.items():
        text=fetch(d/("u"+str(i)),urls[str(i)]).split("<main")[-1].split("</main>")[0]
        s=clean(plain(text)[start:end])
        if re.search("stay safe!|phish bowl|tags email|below are several",s,re.I):
            raise ValueError(f"Check changed article {i}")
        yield "UCLA",str(i),s
    for q in QUERIES:
        for page in range(4):
            body=fetch(d/f"{q}{page}.html",f"https://security.arizona.edu/phishing_alerts?title={q}&page={page}")
            matches=re.findall('field--name-title[^>]*>(.*?)</span>.*?field--name-body[^>]*>(.*?)</div>',body,re.S)
            for title,b in matches:
                if not re.search(r"internship|telework|part\s*-?\s*time|work study|work at your|care worker|position|vacancy|recruitment|earn \$|job|employment offer",title,re.I):
                    continue
                s=re.split(r"\*\s*The University|\*\s*Please do not",plain(b),flags=re.I)[0]
                parts=re.split(r"External (?:E?mail)|\*Attachment:\s*None",s,flags=re.I)
                if len(parts)>1:
                    s=clean(parts[-1])
                    yield "Arizona",digest(s)[:16],s
            if len(matches)<10:
                break
    import html
    for org in BOARDS_NEW:
        jobs=json.loads(fetch(d/(org+".json"),f"https://boards-api.greenhouse.io/v1/boards/{org}/jobs?content=true"))["jobs"]
        for job in sorted(jobs,key=lambda j:digest(str(j["id"])))[:180]:
            yield org,str(job["id"]),clean(plain(html.unescape(job["content"])))


def run(folder):
    d=folder/"large"
    d.mkdir(exist_ok=True)
    old=list(load(folder/"emscad.zip")[0])
    old.extend(t for _,_,t in json.loads((folder/"external.json").read_text()))
    old.extend(s for _,s in list(arizona(folder))+list(alerts(folder)))
    for n in BOARDS+NEW:
        old.extend(t for _,t in collect(folder,n))
    prior={h for file in ["followup.json","field_results.json"]
           for _,_,h in json.loads(Path(file).read_text())["manifest"]}
    rows=[r for r in examples(d) if len(r[2].split())>=25 and digest(r[2]) not in prior]
    print(len(rows),len(old),flush=True)
    # Blockwise sparse cosine screen against older texts and earlier candidates.
    hv=HashingVectorizer(n_features=2**20,ngram_range=(3,3),binary=True,alternate_sign=False,dtype=np.float32)
    ref=hv.transform(old).T.tocsr()
    x=hv.transform(r[2] for r in rows)
    kept=[]
    for i in range(0,len(rows),128):
        block=x[i:i+128]
        prev=(block@ref).max(axis=1).toarray().ravel()
        sim=(block@x.T).toarray()
        for j,v in enumerate(prev):
            if v<.62 and (not kept or sim[j,kept].max()<.62):
                kept.append(i+j)
    result=[rows[i] for i in kept]
    (d/"retained.json").write_text(json.dumps(result))
    from collections import Counter
    print(Counter(n for n,k,t in result))


if __name__=="__main__":
    run(Path(sys.argv[1]))
