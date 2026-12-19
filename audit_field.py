"""Compare the default and both outreach checks at the same fixed cutoff."""
from field_test import Path, json, sys, split, read, matrix, booster, predict, vectorize, np, metrics, CUTOFF
from assemble import digest
from outreach import research_outreach, locked_outreach, deposit_outreach as outreach_check


def compare(texts, y, raw):
    old = np.array([research_outreach(float(v), t)[0] for v,t in zip(raw,texts)])
    locked = np.array([locked_outreach(float(v), t)[0] for v,t in zip(raw,texts)])
    new = np.array([outreach_check(float(v), t)[0] for v,t in zip(raw,texts)])
    flags = [v >= CUTOFF for v in (raw, old, new)]
    results = {name: metrics(y, f) for name,f in zip(("default","before","after"),flags)}
    results["locked"] = metrics(y, locked >= CUTOFF)
    results["added"] = metrics(y, flags[2] & ~flags[1])
    results["removed"] = metrics(y, flags[1] & ~flags[2])
    return results, flags, new


def evaluate(folder, sample):
    rows = json.loads((folder/sample/"retained.json").read_text())
    texts = [t for n,k,t in rows]
    y = np.array([int(n in ("UCLA","Arizona","Brown","UVic")) for n,k,t in rows])
    model, params = booster(), read("lexical.json")
    raw = []
    print(sample, len(rows), flush=True)
    for i in range(0,len(rows),128):
        batch = texts[i:i+128]
        raw.extend(.6*model.inplace_predict(matrix(batch))+.4*predict(vectorize(batch),params))
    fresh, flags, _ = compare(texts,y,np.array(raw))
    print(sample, fresh,flush=True)
    sources = {}
    for n in sorted(set(row[0] for row in rows)):
        mask = np.array([row[0]==n for row in rows])
        sources[n] = [int(mask.sum())]+[int(f[mask].sum()) for f in flags]
    return fresh, sources, [[n,k,digest(t)] for n,k,t in rows]


def run(folder):
    earlier, _, _ = evaluate(folder, "next")
    texts,y,_,_,test = split(folder)
    raw = (.6*np.load(folder/"xgb.npy")+.4*np.load(folder/"lexical.npy"))[test]
    historical, _, scores = compare(texts[test],y[test],raw)
    print(historical,flush=True)
    fresh, sources, manifest = evaluate(folder, "field4")
    report = dict(earlier=earlier, cutoff=CUTOFF, fresh=fresh, sources=sources, historical=historical,
                  curve=[metrics(y[test],scores>=i/100) for i in range(101)])
    Path("field4_results.json").write_text(json.dumps(report,indent=2))
    Path("field4_manifest.json").write_text(json.dumps(manifest))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
