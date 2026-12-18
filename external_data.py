"""Build a local snapshot. Keep raw postings, contact details and text out of Git."""
import html
import json
from pathlib import Path
import re
import sys
from urllib.request import urlopen

from benchmark import load

SOURCES = {
    "vcu": "https://blogs.vcu.edu/phishing/wp-json/wp/v2/posts?search=job&per_page=100",
    "uvic": "https://onlineacademiccommunity.uvic.ca/phishbowl/wp-json/wp/v2/posts?search=job&per_page=100",
    "zoox": "https://api.lever.co/v0/postings/zoox?mode=json&limit=100",
    "palantir": "https://api.lever.co/v0/postings/palantir?mode=json&limit=100",
    "duo": "https://boards-api.greenhouse.io/v1/boards/duolingo/jobs?content=true",
    "remote": "https://remoteok.com/api"
}
# Opening phrases remove VCU editorial commentary and email headers.
START = {3361:"Dear Victim",3331:"Hello Individual",3322:"Hello Student",3319:"Dear Student",
         3178:"Job Description!",3099:"Service Request #",3088:"Internship Work Order",
         3074:"Hello How",3071:"Dear Potential",2885:"Good Day,",2732:"Good Morning",
         2721:"Hello",2719:"Hi There,"}


def plain(s):
    return " ".join(html.unescape(re.sub("<[^>]*>", " ", s)).split())


def collect(folder, name):
    path = folder / (name+".json")
    if not path.exists():
        with urlopen(SOURCES[name], timeout=60) as response:
            path.write_bytes(response.read())
    data = json.loads(path.read_bytes())
    for r in (data["jobs"] if name in ("duo","sweetgreen","glossier","twitch","figma","robinhood") else data):
        if "id" not in r:
            continue
        key = r["id"]
        if name=="uvic":
            if key in (2060,1621,1651,1627) or key > 2254:
                continue
            quotes = re.findall("<blockquote[^>]*>(.*?)</blockquote>",r["content"]["rendered"],re.S)
            if not quotes:
                continue
            lines = html.unescape(re.sub("<[^>]*>", "\n", max(quotes,key=len))).splitlines()
            body = " ".join(line.strip() for line in lines if not re.match(
                r"^(from:|subject:|sender:|attachment|notice:|you don|to:|date:|sent:)",line.strip(),re.I))
        elif name=="vcu":
            if key not in START:
                continue
            text = plain(r["content"]["rendered"])
            body = text[text.index(START[key]):]
        elif name in ("duo","sweetgreen","glossier","twitch","figma","robinhood"):
            body = plain(html.unescape(r["content"]))
        elif name=="remote":
            body = plain(r["description"])
        else:
            body = r["descriptionPlain"]+" "+" ".join(plain(item["content"]) for item in r["lists"])
        body = re.sub(r"\S+@\S+|https?://\S+|\[[^\]]{0,60}\]|<[^>]{0,50}>|\*{2,}", " ",body)
        body = " ".join(body.split())
        if len(body.split()) >= 25:
            yield str(key), body


def grams(text):
    words = re.findall("[a-z]+", text.lower())
    return set(zip(words,words[1:],words[2:]))


def build(folder):
    texts, _, _, _ = load(folder/"emscad.zip")
    previous = {" ".join(t.lower().split()) for t in texts}
    rows = []
    kept = []
    audit = {}
    for source in SOURCES:
        audit[source] = dict(eligible=0, retained=0)
        for key,text in collect(folder,source):
            audit[source]["eligible"] += 1
            g = grams(text)
            if len(g)<10 or text.lower() in previous:
                continue
            if any(len(g & h) >= .45*len(g | h) for h in kept):
                continue
            kept.append(g)
            rows.append([source,key,text])
            audit[source]["retained"] += 1
    # Also exclude templates shared with the historical corpus.
    from sklearn.feature_extraction.text import TfidfVectorizer
    v = TfidfVectorizer(ngram_range=(1,2),min_df=2, max_features=60000)
    old = v.fit_transform(texts)
    similarity = (v.transform([t for _,_,t in rows]) @ old.T).max(axis=1).toarray().ravel()
    rows = [r for r,s in zip(rows,similarity) if s < .85]
    for source in audit:
        audit[source]["retained"] = sum(r[0]==source for r in rows)
    print(audit)
    (folder/"external.json").write_text(json.dumps(rows))
    (folder/"audit.json").write_text(json.dumps(audit))


if __name__ == "__main__":
    build(Path(sys.argv[1]))


