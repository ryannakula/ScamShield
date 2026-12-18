"""Screen public recruitment forwards, phishing reports and job listings."""
import gzip
import html
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from assemble import fetch, digest, clean, plain, load, alerts, arizona, collect, BOARDS, NEW

CONFIG = json.loads(Path("field_sources.json").read_text())


def messages(d):
    for p in sorted(d.glob("*.gz")):
        archive = gzip.decompress(p.read_bytes()).decode("utf8", "replace")
        for index, message in enumerate(re.split(r"(?m)^From \S+ at \S+  ", archive)[1:]):
            body = message.partition("\n\n")[2].split("-------------- next part")[0]
            yield f"{p.name}:{index}", body


def recruiting(d, cfg):
    for name in sorted(set(k.split(':')[0] for k in cfg['mit'])):
        if not (d/name).exists():
            from urllib.request import urlopen
            (d/name).write_bytes(urlopen('https://mailman.mit.edu/pipermail/bioundgrd/'+name,timeout=60).read())
    for key,body in messages(d):
        if key not in cfg["mit"]:
            continue
        body = re.sub(r'(?im)^(?:begin forwarded|from:|sent:|date:|subject:|to:|cc:|.*?wrote:).*$', '',body)
        body = re.sub(r'\S+ at \S+\.\w+|<[^>]+>', ' ',body)
        t = clean(body)
        if len(t.split()) >= 25:
            yield 'MIT recruiting', key, t


def alerts4(d, cfg):
    for q in cfg['uv']:
        url = "https://onlineacademiccommunity.uvic.ca/phishbowl/wp-json/wp/v2/posts?search="+(q or "assistant")+"&per_page=100"
        for row in json.loads(fetch(d/("uv"+q),url)):
            if row["id"] not in cfg['uv_ids']:
                continue
            quotes = re.findall("<blockquote[^>]*>(.*?)</blockquote>",row["content"]["rendered"],re.S)
            if quotes:
                lines = html.unescape(re.sub("<[^>]*>", "\n", max(quotes,key=len))).splitlines()
                t = clean(" ".join(line.strip() for line in lines if not re.match(
                    r"^(from:|subject:|sender:|attachment|notice:|you don|to:|date:|sent:)",line.strip(),re.I)))
                if len(t.split()) >= 25:
                    yield "UVic",str(row['id']),t
    for query in cfg["az"]:
        q = query.rstrip("1234")
        page = query[len(q):] or "0"
        body = fetch(d/("az"+query),f"https://security.arizona.edu/phishing_alerts?title={q}&page={page}")
        for title,b in re.findall('field--name-title[^>]*>(.*?)</span>.*?field--name-body[^>]*>(.*?)</div>',body,re.S):
            s = re.split(r"\*\s*The University|\*\s*Please do not",plain(b),flags=re.I)[0]
            parts = re.split(r"External (?:E?mail)|\*Attachment:\s*None",s,flags=re.I)
            t = clean(parts[-1])
            if len(parts)>1 and len(t.split())>=25 and re.search(r"\b(?:job|position|assistant|employment|internship|hiring|tutor|tutoring|recruitment)\b", t,re.I):
                yield "Arizona",digest(t)[:16],t

def brown(d):
    for slug in CONFIG["brown"]:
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
    yield from alerts4(d,CONFIG)
    yield from recruiting(d,CONFIG)
    for name in CONFIG["boards"]:
        data = fetch(d/(name+".json"), f"https://boards-api.greenhouse.io/v1/boards/{name}/jobs?content=true")
        for job in sorted(json.loads(data)["jobs"],key=lambda j:digest(str(j["id"])))[:340]:
            message = clean(plain(html.unescape(job["content"])))
            if len(message.split()) >= 25:
                yield name,str(job["id"]),message


def run(folder):
    d = folder/"field4"
    d.mkdir(exist_ok=True)
    old = list(load(folder/"emscad.zip")[0])
    for file in ("external.json","large/retained.json","next/retained.json"):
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
    result = [rows[i] for i in kept if rows[i][1] not in CONFIG["excluded_nonjobs"]]
    (d/"retained.json").write_text(json.dumps(result))
    from collections import Counter
    print(len(result),Counter(n for n,k,t in result))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
