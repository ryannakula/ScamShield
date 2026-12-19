"""Compare the default and both outreach checks at the same fixed cutoff."""
from field_test import Path, json, sys, split, read, matrix, booster, predict, vectorize, np, metrics, CUTOFF
from assemble import digest
from outreach import screening_outreach, municipal_outreach as outreach_check


def compare(texts, y, raw, labeled=None):
    old = np.array([screening_outreach(float(v), t)[0] for v,t in zip(raw,texts)])
    new = np.array([outreach_check(float(v), t)[0] for v,t in zip(raw,texts)])
    flags = [v >= CUTOFF for v in (raw, old, new)]
    if labeled is None:
        labeled = np.ones(len(y), dtype=bool)
    y = y[labeled]
    tested = [flag[labeled] for flag in flags]
    results = {name: metrics(y, f) for name,f in zip(("default","before","after"),tested)}
    results["added"] = metrics(y, tested[2] & ~tested[1])
    results["removed"] = metrics(y, tested[1] & ~tested[2])
    return results, flags, new


def evaluate(folder, sample):
    rows = json.loads((folder/sample/"retained.json").read_text())
    if sample == "field6":
        rows.extend(json.loads((folder/sample/"extra.json").read_text()))
    texts = [t for n,k,t in rows]
    y = np.array([int(n in ("UCLA","Arizona","Brown","UVic","Ohio","Mount Holyoke","Syracuse","Puget Sound")) for n,k,t in rows])
    model, params = booster(), read("lexical.json")
    raw = []
    print(sample, len(rows), flush=True)
    for i in range(0,len(rows),128):
        batch = texts[i:i+128]
        raw.extend(.6*model.inplace_predict(matrix(batch))+.4*predict(vectorize(batch),params))
    labeled = np.array([n != "Hiring forum" for n,k,t in rows])
    raw = np.array(raw)
    fresh, flags, _ = compare(texts,y,raw,labeled)
    print(sample, fresh,flush=True)
    sources = {}
    for n in sorted(set(row[0] for row in rows)):
        mask = np.array([row[0]==n for row in rows])
        sources[n] = [int(mask.sum())]+[int(f[mask].sum()) for f in flags]
    return fresh, sources, [[n,k,digest(t)] for n,k,t in rows]


def run(folder):
    earlier, _, _ = evaluate(folder, "field5")
    texts,y,_,_,test = split(folder)
    raw = (.6*np.load(folder/"xgb.npy")+.4*np.load(folder/"lexical.npy"))[test]
    historical, _, scores = compare(texts[test],y[test],raw)
    print(historical,flush=True)
    previous = dict(earlier=earlier, historical=historical, curve=[metrics(y[test],scores>=i/100) for i in range(101)])
    (folder/"field6/previous.json").write_text(json.dumps(previous))
    finish(folder)


def finish(folder):
    previous = json.loads((folder/"field6/previous.json").read_text())
    fresh, sources, manifest = evaluate(folder, "field6")
    report = dict(**previous,cutoff=CUTOFF,fresh=fresh,sources=sources)
    Path("municipal_results.json").write_text(json.dumps(report,indent=2))
    Path("municipal_manifest.json").write_text(json.dumps(manifest,separators=(',',':')))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
