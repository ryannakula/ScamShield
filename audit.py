import json
import sys
from pathlib import Path

import numpy as np
from benchmark import metrics
from inference import booster, matrix, read
from lexical import predict, split, vectorize
from outreach import cues, score
from tune import select


def fresh(folder, selected, sources, label):
    rows = [r for r in json.loads((folder/"external.json").read_text()) if r[0] in sources]
    texts = [s for _,_,s in rows]
    y = np.array([int(n in ("uvic","vcu")) for n,_,_ in rows])
    tree = booster().inplace_predict(matrix(texts))
    full = predict(vectorize(texts), read("lexical.json"))
    flags = [cues(s) for s in texts]
    before = .6*tree+.4*full >= read("tuning.json")["validation"]["Tree + full text"]["cutoff"]
    after = score(tree,full,flags,selected["weight"]) >= selected["cutoff"]
    if label == "remote":
        return dict(count=len(y), before=int(before.sum()), after=int(after.sum()))
    return dict(before=metrics(y,before),after=metrics(y,after),
                by_source={n:[sum(k==n for k,_,_ in rows),
                              sum(int(b) for (k,_,_),b in zip(rows,before) if k==n),
                              sum(int(b) for (k,_,_),b in zip(rows,after) if k==n)] for n in sources})


def run(folder, final):
    texts,y,_,val,test = split(folder)
    t,f = [np.load(folder/(n+".npy")) for n in ["xgb","lexical"]]
    flags = [cues(s) for s in texts[val]]
    choices = []
    for w in [.2,.3,.4,.5,.6,.7,.8]:
        v = score(t[val],f[val],flags,w)
        cutoff = select(y[val],v,55)
        choices.append(dict(weight=w,cutoff=cutoff, **metrics(y[val], v>=cutoff)))
    selected = max(choices,key=lambda a:(a["tp"],-a["fp"]))
    assert selected["cutoff"] < .8
    dev = fresh(folder,selected,["vcu","zoox"],"dev")
    print(selected,dev,flush=True)
    if not final:
        return
    s = score(t[test],f[test],[cues(z) for z in texts[test]],selected["weight"])
    old = read("tuning.json")["test"]["Tree + full text"]
    report = dict(validation=selected,development=dev,counts=json.loads((folder/"audit.json").read_text()),
                  historical=dict(before=old,after=metrics(y[test],s>=selected["cutoff"])),
                  independent=fresh(folder,selected,["uvic","duo","palantir"],"test"),
                  remote=fresh(folder,selected,["remote"],"remote"))
    print(report["historical"],report["independent"],report["remote"])
    report["curve"]=[metrics(y[test],s>=i/100) for i in range(101)]
    Path("external_results.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--final" in sys.argv)

