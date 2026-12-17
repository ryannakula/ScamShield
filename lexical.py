"""A full-description text signal to complement the short transformer input."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize

from benchmark import load


def vectorize(texts):
    x = HashingVectorizer(n_features=65536, alternate_sign=False, norm=None,
                          ngram_range=(1, 2), dtype=np.float32).transform(texts)
    x.data = 1 + np.log(x.data)
    return normalize(x, copy=False)


def predict(x, params):
    weights = np.asarray(params["weights"], dtype=np.float32) * params["scale"]
    return expit(x @ weights + params["bias"])


def split(folder):
    texts, y, groups, digest = load(folder / "emscad.zip")
    assert digest == json.loads(Path("comparison.json").read_text())["csv_sha256"]
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    test, val, *rest = [idx for _,idx in cv.split(texts,y,groups)]
    return texts, y, np.concatenate(rest), val, test


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    texts, y, train, _, _ = split(folder)
    x = vectorize(texts)
    clf = LogisticRegression(C=12, class_weight="balanced", max_iter=300, solver="liblinear")
    clf.fit(x[train], y[train])
    scale = float(np.abs(clf.coef_).max()/32767)
    params = dict(weights=np.rint(clf.coef_[0]/scale).astype(int).tolist(),
                  scale=scale, bias=float(clf.intercept_[0]))
    Path("lexical.json").write_text(json.dumps(params, separators=(",",":")))
    np.save(folder / "lexical.npy", predict(x, params))

