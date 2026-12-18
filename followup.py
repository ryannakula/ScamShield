"""Second batch. The earlier Arizona sample now counts as development."""
from field_test import (Path, json, re, sys, urlopen, hashlib, plain, split, read,
                        matrix, booster, predict, vectorize, np, metrics, CUTOFF)
from external_data import collect, grams, SOURCES
from outreach import evidence, guarded
from sklearn.feature_extraction.text import TfidfVectorizer

NEW = ["theblacktux","jobandtalent","goodleap","bluebottlecoffee",
       "sweetgreen","glossier","twitch","figma","robinhood"]
for org in NEW[:4]:
    SOURCES[org] = "https://api.lever.co/v0/postings/"+org+"?mode=json&limit=100"
for org in NEW[4:]:
    SOURCES[org] = "https://boards-api.greenhouse.io/v1/boards/"+org+"/jobs?content=true"


def alerts(folder):
    for query,count in [("assistant",3),("employment",1),("opportunity",2)]:
        for page in range(count):
            p = folder/f"az{query}{page}.html"
            if not p.exists():
                url = f"https://security.arizona.edu/phishing_alerts?title={query}&page={page}"
                with urlopen(url,timeout=30) as res:
                    p.write_bytes(res.read())
            pairs = re.findall('field--name-title[^>]*>(.*?)</span>.*?field--name-body[^>]*>(.*?)</div>',
                               p.read_text(encoding="utf8"),re.S)
            for title,body in pairs:
                if not re.search("job|employ|assistant|internship|earn weekly|paid opportunity|data entry",title,re.I):
                    continue
                s = re.split(r"\*\s*The University|\*\s*Please do not", plain(body),flags=re.I)[0]
                parts = re.split(r"External (?:E?mail)|\*Attachment:\s*None",s,flags=re.I)
                if len(parts)<2:
                    continue
                s = re.sub(r"<[^>]*>|\S+@\S+|https?://\S+"," ",parts[-1])
                s = " ".join(s.split())
                if len(s.split())>=25:
                    yield hashlib.sha256(s.encode()).hexdigest()[:16],s


def check(rows):
    texts = [r[2] for r in rows]
    y = np.array([int(r[0]=="arizona") for r in rows])
    raw = .6*booster().inplace_predict(matrix(texts))+.4*predict(vectorize(texts), read("lexical.json"))
    revised = np.array([guarded(float(v),evidence(t)) for v,t in zip(raw,texts)])
    result = compare(y,raw,revised)
    result["sources"] = {}
    for n in sorted(set(r[0] for r in rows)):
        take = np.array([r[0]==n for r in rows])
        result["sources"][n]=[int(take.sum()),int(sum(raw[take]>=CUTOFF)),int(sum(revised[take]>=CUTOFF))]
    return result


def compare(y,raw,revised):
    return dict(before=metrics(y,raw>=CUTOFF),after=metrics(y,revised>=CUTOFF))


def run(folder):
    from field_test import reserve
    texts,y,_,_,test = split(folder)
    earlier = json.loads((folder/"external.json").read_text())
    first = reserve(folder,texts,earlier)
    others = earlier + first
    seen = [grams(t) for _,_,t in others]
    rows = []
    for n in ["arizona"]+NEW:
        for key,s in (alerts(folder) if n=="arizona" else collect(folder,n)):
            g = grams(s)
            if len(g)<10 or any(len(g & h)>=.45*(len(g)+len(h))/1.45 for h in seen):
                continue
            seen.append(g)
            rows.append([n,key,s])
    vector = TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=60000)
    x = vector.fit_transform(list(texts)+[t for _,_,t in others])
    sims = (vector.transform([s for _,_,s in rows])@x.T).max(axis=1).toarray().ravel()
    rows = [row for row,sim in zip(rows,sims) if sim < .85]
    raw = (.6*np.load(folder/"xgb.npy")+.4*np.load(folder/"lexical.npy"))[test]
    revised = np.array([guarded(float(v), evidence(t)) for v,t in zip(raw,texts[test])])
    report = dict(historical=compare(y[test],raw,revised), cutoff=CUTOFF, first=check(first),
                  fresh=check(rows))
    print(report,flush=True)
    report["curve"] = [metrics(y[test],revised>=i/100) for i in range(101)]
    report["manifest"] = [[n,k,hashlib.sha256(s.encode()).hexdigest()] for n,k,s in rows]
    Path("followup.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))

