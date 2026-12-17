"""Frozen DistilBERT plus logistic head, evaluated against and alongside XGBoost."""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from benchmark import load, metrics
from trees import choose

URL = "https://huggingface.co/Xenova/distilbert-base-uncased/resolve/5d73105e39e322b779ff7a8fcd11530fa579165b/"


def encoder(folder):
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.enable_truncation(max_length=24)
    tok.enable_padding(length=24)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    session = ort.InferenceSession(str(folder / "distil.onnx"), options, providers=["CPUExecutionProvider"])
    return tok, session


def embed(session, ids):
    mask = (ids != 0).astype(np.int64)
    hidden = session.run(None, {"input_ids": ids, "attention_mask": mask})[0]
    # This masked language model outputs vocabulary logits. Keep every 32nd
    # vocabulary coordinate before pooling, independent of labels or split.
    assert hidden.shape[-1] == 30522
    return (hidden[:, :, ::32] * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)


def run(folder):
    texts, y, groups, digest = load(folder / "emscad.zip")
    assert digest == json.loads(Path("results.json").read_text())["csv_sha256"]
    test, val, *rest = [i for _, i in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(texts,y,groups)]
    train = np.concatenate(rest)
    from inference import download
    download(folder)
    tok, session = encoder(folder)
    ids = np.array([tok.encode(t[:512]).ids for t in texts], dtype=np.int64)
    unique, inverse = np.unique(ids, axis=0, return_inverse=True)
    features = []
    for i in range(0, len(unique), 32):
        features.append(embed(session, unique[i:i+32]))
        if i % 640 == 0:
            print(i, len(unique), flush=True)
    x = np.vstack(features)[inverse.reshape(-1)]
    np.save(folder / "embeddings.npy", x)
    evaluate(folder, x, y, digest, train, val, test)


def evaluate(folder, x, y, digest, train, val, test):
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(x[train])
    head = LogisticRegression(C=.02, max_iter=500, class_weight="balanced").fit(
        scaler.transform(x[train]), y[train])
    head.coef_ /= scaler.scale_
    head.intercept_ -= head.coef_ @ scaler.mean_
    bert = head.predict_proba(x)[:, 1]
    tree = np.load(folder / "xgb.npy")
    scores = {"XGBoost": tree, "DistilBERT": bert, "Blend": .75*tree+.25*bert}
    validation = {k: choose(y[val], v[val]) for k,v in scores.items()}
    winner = max(validation, key=lambda k: (validation[k]["precision"] >= .45, validation[k]["f2"]))
    results = {k: metrics(y[test], v[test] >= validation[k]["cutoff"]) for k,v in scores.items()}
    report = dict(csv_sha256=digest, validation=validation, winner=winner, test=results)
    print(report)
    curves(y[test], {k:v[test] for k,v in scores.items()})
    Path("comparison.json").write_text(json.dumps(report, indent=2))
    Path("head.json").write_text(json.dumps(dict(weights=head.coef_[0].tolist(), bias=head.intercept_[0])))


def curves(labels, scores):
    data = {name: [metrics(labels, v >= i/100) for i in range(101)]
            for name, v in scores.items()}
    Path("curves.json").write_text(json.dumps(data))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
