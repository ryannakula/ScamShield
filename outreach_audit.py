"""Compare the default and both outreach checks at the same fixed cutoff."""
from field_test import Path, json, sys, split, read, matrix, booster, predict, vectorize, np, metrics, CUTOFF
from assemble import digest
from outreach import guarded, evidence, previous_outreach as outreach_check


def compare(texts, y, raw):
    old = np.array([guarded(float(v), evidence(t)) for v,t in zip(raw,texts)])
    new = np.array([outreach_check(float(v), t)[0] for v,t in zip(raw,texts)])
    flags = [v >= CUTOFF for v in (raw, old, new)]
    results = {name: metrics(y, f) for name,f in zip(("default","before","after"),flags)}
    results["added"] = metrics(y, flags[2] & ~flags[1])
    results["removed"] = metrics(y, flags[1] & ~flags[2])
    return results, flags, new


def run(folder):
    rows = json.loads((folder/"large/retained.json").read_text())
    texts = [t for n,k,t in rows]
    y = np.array([int(n in ("UCLA","Arizona")) for n,k,t in rows])
    model, params = booster(), read("lexical.json")
    raw = []
    for i in range(0,len(rows),128):
        batch = texts[i:i+128]
        raw.extend(.6*model.inplace_predict(matrix(batch))+.4*predict(vectorize(batch),params))
    fresh, flags, _ = compare(texts,y,np.array(raw))
    print(fresh,flush=True)
    sources = {}
    for n in sorted(set(row[0] for row in rows)):
        mask = np.array([row[0]==n for row in rows])
        sources[n] = [int(mask.sum())]+[int(f[mask].sum()) for f in flags]
    texts,y,_,_,test = split(folder)
    raw = (.6*np.load(folder/"xgb.npy")+.4*np.load(folder/"lexical.npy"))[test]
    historical, _, scores = compare(texts[test],y[test],raw)
    print(historical)
    report = dict(cutoff=CUTOFF, fresh=fresh, sources=sources, historical=historical,
                  curve=[metrics(y[test],scores>=i/100) for i in range(101)])
    Path("outreach_results.json").write_text(json.dumps(report,indent=2))
    Path("outreach_manifest.json").write_text(json.dumps([[n,k,digest(t)] for n,k,t in rows]))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
