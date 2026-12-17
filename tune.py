"""Parameter-efficient DistilBERT tuning and validation-only model selection."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score
from benchmark import metrics
from lexical import split


def forward(x, params):
    gamma, beta, w, b = params
    h = np.tanh(x * gamma + beta)
    return h, expit(h @ w + b)


def gradient(x, y, params):
    """Balanced binary cross entropy, positive examples weighted eight times."""
    h, prob = forward(x, params)
    d = (prob-y) * (1+7*y) / len(y)
    dh = (1-h*h) * (d[:, None]*params[2])
    return [(dh*x).sum(0), dh.sum(0), h.T @ d, np.array([d.sum()])]


def train(x, y, tr, val, initial, tune):
    rng = np.random.default_rng(42)
    params = [*initial, rng.normal(0, .012, x.shape[1]), np.zeros(1)]
    params = [a.astype(np.float32).copy() for a in params]
    m, v = [[np.zeros_like(a) for a in params] for _ in range(2)]
    step, best = 0, -1
    for epoch in range(1, 13):
        order = rng.permutation(tr)
        for i in range(0, len(order), 128):
            idx = order[i:i+128]
            grads = gradient(x[idx], y[idx], params)
            step += 1
            for j, g in enumerate(grads):
                if not tune and j < 2:
                    continue
                m[j] = .9*m[j]+.1*g
                v[j] = .999*v[j]+.001*g*g
                lr = .002 if j < 2 else .003
                params[j] -= lr*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        ap = average_precision_score(y[val], forward(x[val],params)[1])
        if ap > best:
            best, chosen, saved = ap, epoch, [p.copy() for p in params]
    return saved, chosen


def select(y, scores, cap):
    """Maximize validation recall with a false-alarm budget. Respect tied scores."""
    idx = np.argsort(-scores)
    tp = y[idx].cumsum()
    fp = np.arange(1,len(y)+1)-tp
    eligible = (fp <= cap) & np.r_[scores[idx][:-1] != scores[idx][1:], True]
    # Equal recall favors the higher cutoff and fewer false alarms.
    if not eligible.any():
        return 1.01
    return float(scores[idx[np.argmax(np.where(eligible,tp,-1))]])


def run(folder):
    _, labels, tr, val, test = split(folder)
    states = np.load(folder/"states.npz")
    x, y = states["x"], labels.astype(np.float32)
    initial = [states["gamma"], states["beta"]]
    metadata = {}
    scores = {}
    for tune, name in [(False,"Frozen control"), (True,"Tuned DistilBERT")]:
        params, epoch = train(x,y,tr,val,initial,tune)
        metadata[name] = dict(epoch=epoch, scale_change=float(np.linalg.norm(params[0]-initial[0])),
                              bias_change=float(np.linalg.norm(params[1]-initial[1])))
        scores[name] = forward(x,params)[1]
    assert metadata["Tuned DistilBERT"]["scale_change"] > 0
    tree = np.load(folder/"xgb.npy")
    full = np.load(folder/"lexical.npy")
    tuned = scores["Tuned DistilBERT"]
    scores["Full text"] = full
    scores["Tree + full text"] = .6*tree+.4*full
    scores["Tree + tuned"] = .75*tree+.25*tuned
    scores["Hybrid"] = .5*tree+.3*full+.2*tuned
    old = json.loads(Path("comparison.json").read_text())
    cap = old["validation"]["Blend"]["fp"]-1
    validation = {}
    for name,s in scores.items():
        threshold = select(labels[val],s[val],cap)
        validation[name] = dict(cutoff=threshold, ap=float(average_precision_score(labels[val],s[val])),
                                **metrics(labels[val],s[val] >= threshold))
    options = [k for k in scores if k != "Frozen control"]
    best = max(options, key=lambda k: (validation[k]["tp"], -validation[k]["fp"]))
    results = {k:metrics(labels[test],s[test]>=validation[k]["cutoff"]) for k,s in scores.items()}
    report = dict(metadata=metadata, validation=validation, test=results, candidate=best, cap=cap)
    Path("tuning.json").write_text(json.dumps(report,indent=2))
    Path("tuned.json").write_text(json.dumps([p.tolist() for p in params]))
    Path("tuned_curves.json").write_text(json.dumps({
        k:[metrics(labels[test],s[test]>=i/100) for i in range(101)]
        for k,s in scores.items() if k in options}))
    print(best, metadata)
    for name in scores:
        print(name, validation[name]["tp"],validation[name]["fp"],results[name])


if __name__ == "__main__":
    run(Path(sys.argv[1]))

