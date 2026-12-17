"""Prediction and TreeSHAP attribution for the dashboard."""
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import xgboost as xgb
from trees import SHAPE, shape

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


TERMS = read("terms.json")
NAMES = TERMS + SHAPE


def matrix(texts):
    rows = []
    for text in texts:
        words = re.findall("[a-z]+", text.lower())
        tokens = set(words)
        tokens.update(a+" "+b for a,b in zip(words, words[1:]))
        rows.append([int(t in tokens) for t in TERMS] + shape(text))
    return np.asarray(rows, dtype=np.float32)


def booster():
    model = xgb.Booster()
    model.load_model(ROOT / "booster.json")
    model.set_param({"nthread": 2})
    return model


def explain(model, texts):
    values = matrix(texts)
    data = xgb.DMatrix(values, nthread=2)
    shap = model.predict(data, pred_contribs=True)
    np.testing.assert_allclose(shap.sum(axis=1), model.predict(data, output_margin=True), atol=2e-5)
    return model.predict(data), shap, values


FILES = {
    "distil.onnx": ("onnx/model_quantized.onnx", "52ff4db0aaa896d9af790a1464373a77923dcd27d0479859f429598c888d8b09"),
    "tokenizer.json": ("tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66")
}


def download(folder):
    from contextual import URL
    folder.mkdir(parents=True, exist_ok=True)
    for name, (remote, digest) in FILES.items():
        path = folder / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        with urlopen(URL+remote, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("Unexpected checkpoint checksum")
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
            f.write(payload)
        os.replace(f.name, path)


def contextual_score(pair, text):
    from contextual import embed
    tokenizer, session = pair
    ids = np.array([tokenizer.encode(text[:512]).ids], dtype=np.int64)
    head = read("head.json")
    raw = embed(session, ids)[0] @ head["weights"] + head["bias"]
    return float(1/(1+np.exp(-raw)))


def tuned_score(pair, text, include_full):
    from encoder import pool
    from tune import forward
    from lexical import predict, vectorize
    tok, session, _ = pair
    ids = np.array([tok.encode(text[:768]).ids], dtype=np.int64)
    params = [np.asarray(a, dtype=np.float32) for a in read("tuned.json")]
    score = float(forward(pool(session, ids), params)[1][0])
    full = float(predict(vectorize([text]), read("lexical.json"))[0]) if include_full else None
    return score, full
