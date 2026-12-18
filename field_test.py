"""New sources for a locked follow-up test, after correcting warning language."""
from pathlib import Path
import json, re, sys, hashlib
from urllib.request import urlopen
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from external_data import collect, grams, plain, SOURCES
from lexical import split, predict, vectorize
from inference import read, booster, matrix
from outreach import adjusted, evidence
from benchmark import metrics

AZ = "https://security.arizona.edu/phishing_alerts?title=job&page="
BOARDS = ["gohighlevel","veeva","theathletic","gopuff","rover"]
for board in BOARDS:
    SOURCES[board] = "https://api.lever.co/v0/postings/"+board+"?mode=json&limit=100"
CUTOFF = read("tuning.json")["validation"]["Tree + full text"]["cutoff"]


def arizona(folder):
    for page in range(4):
        p = folder/f"az{page}.html"
        if not p.exists():
            with urlopen(AZ+str(page),timeout=30) as res:
                p.write_bytes(res.read())
        bodies = re.findall('field--name-body[^>]*>(.*?)</div>',p.read_text(encoding="utf8"),re.S)
        for body in bodies:
            s = re.split(r"\*\s*The University|\*\s*Please do not", plain(body), flags=re.I)[0]
            parts = re.split(r"External (?:E?mail)|\*Attachment:\s*None",s,flags=re.I)
            if len(parts)<2:
                continue
            s = re.sub(r"<[^>]*>|\S+@\S+|https?://\S+"," ",parts[-1])
            s = " ".join(s.split())
            if len(s.split())>=25:
                yield hashlib.sha256(s.encode()).hexdigest()[:16],s


def reserve(folder, old, rows):
    seen = [grams(t) for _,_,t in rows]
    test = []
    for n in ["arizona"]+BOARDS:
        for key,s in (arizona(folder) if n=="arizona" else collect(folder,n)):
            g = grams(s)
            if len(g)<10 or any(len(g & h)>=.45*(len(g)+len(h))/1.45 for h in seen):
                continue
            seen.append(g)
            test.append([n,key,s])
    vector = TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=60000)
    x = vector.fit_transform(list(old)+[t for _,_,t in rows])
    sims = (vector.transform([s for _,_,s in test])@x.T).max(axis=1).toarray().ravel()
    return [row for row,sim in zip(test,sims) if sim < .85]


def evaluate(labels, texts, raw):
    revised = np.array([adjusted(float(v),evidence(t)) for v,t in zip(raw,texts)])
    return dict(before=metrics(labels,raw>=CUTOFF),after=metrics(labels,revised>=CUTOFF)),revised


def check(rows):
    texts = [r[2] for r in rows]
    labels = np.array([int(r[0] in ("arizona","vcu","uvic")) for r in rows])
    raw = .6*booster().inplace_predict(matrix(texts))+.4*predict(vectorize(texts),read("lexical.json"))
    stats,updated = evaluate(labels,texts,raw)
    stats["sources"] = {}
    for source in sorted(set(r[0] for r in rows)):
        mask = np.array([r[0]==source for r in rows])
        stats["sources"][source] = [int(mask.sum()),int(sum(raw[mask]>=CUTOFF)),int(sum(updated[mask]>=CUTOFF))]
    return stats


def run(folder,final):
    texts,y,_,val,test = split(folder)
    rows = json.loads((folder/"external.json").read_text())
    raw = .6*np.load(folder/"xgb.npy")+.4*np.load(folder/"lexical.npy")
    historical,values = evaluate(y[test],texts[test],raw[test])
    report = dict(historical=historical,cutoff=CUTOFF,
                  validation=evaluate(y[val],texts[val],raw[val])[0],
                  development=check([r for r in rows if r[0] in ("vcu","zoox")]),
                  exploratory=check([r for r in rows if r[0] in ("uvic","duo","palantir")]))
    for k,v in report.items():
        if isinstance(v,dict):
            print(k,[(v[m]["tp"],v[m]["fp"]) for m in ["before","after"]],flush=True)
    if not final:
        return
    fresh = reserve(folder,texts,rows)
    report["external"] = check(fresh)
    print(report["external"])
    report["curve"] = [metrics(y[test],values>=i/100) for i in range(101)]
    report["manifest"] = [[n,k,hashlib.sha256(s.encode()).hexdigest()] for n,k,s in rows+fresh]
    Path("field_results.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]),"--final" in sys.argv)


