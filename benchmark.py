"""Run from the repository root with the Kaggle ZIP as the first argument."""
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

import model as original


def load(path):
    with ZipFile(path) as archive:
        raw = archive.read("fake_job_postings.csv")
    data = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    texts = [row["description"] for row in data]
    labels = np.array([int(row["fraudulent"]) for row in data])
    groups = [" ".join(original.tokens(t)[:40]) for t in texts]
    assert len(data) == 17880 and labels.sum() == 866
    return np.array(texts, dtype=object), labels, groups, hashlib.sha256(raw).hexdigest()


def metrics(y, guesses):
    tn, fp, fn, tp = map(int, confusion_matrix(y, guesses, labels=[0, 1]).ravel())
    return dict(accuracy=(tp+tn)/len(y), precision=tp/max(1, tp+fp),
                recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn), tn=tn, fp=fp, fn=fn, tp=tp)


def run(path):
    texts, y, groups, digest = load(path)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    folds = [idx for _, idx in cv.split(texts, y, groups)]
    test, val, *rest = folds
    train = np.concatenate(rest)
    partitions = dict(train=train, validation=val, test=test)
    assert sum(len(set(np.array(groups, dtype=object)[i])) for i in partitions.values()) == len(set(groups))
    sizes = {k: [len(i), int(y[i].sum())] for k, i in partitions.items()}
    print(sizes, flush=True)
    vectorizer = TfidfVectorizer(token_pattern=r"[a-z]+", min_df=5, max_features=6000,
                                 sublinear_tf=True)
    x = vectorizer.fit_transform(texts[train])
    valid = vectorizer.transform(texts[val])
    candidates = {
        "Complement NB": ComplementNB(alpha=0.1),
        "Logistic regression": LogisticRegression(C=10, class_weight="balanced", max_iter=500),
        "Linear SVM": LinearSVC(C=1, class_weight="balanced", random_state=42, dual=False)
    }
    models = {}
    validation = {}
    for name, estimator in candidates.items():
        estimator.fit(x, y[train])
        if name == "Complement NB":
            w = estimator.feature_log_prob_[1] - estimator.feature_log_prob_[0]
        else:
            w = estimator.coef_[0]
        # Tune the cutoff directly on the linear score, absorbing any intercept.
        scores = valid @ w
        p, r, cutoffs = precision_recall_curve(y[val], scores)
        best = np.argmax((2*p*r / np.maximum(p+r, 1e-15))[:-1])
        cutoff = float(cutoffs[best])
        validation[name] = metrics(y[val], scores >= cutoff)
        models[name] = (w, cutoff)
    winner = max(validation, key=lambda k: validation[k]["f1"])
    held = vectorizer.transform(texts[test])
    legacy = original.train(original.rows("train.csv"))
    old = [original.predict(legacy, t) for t in texts[test]]
    results = {"Always ordinary": metrics(y[test], np.zeros(len(test))),
               "Original synthetic NB": metrics(y[test], [int(v or 0) for v in old])}
    for name, (w, cutoff) in models.items():
        results[name] = metrics(y[test], held @ w >= cutoff)
    report = dict(csv_sha256=digest, sizes=sizes, groups=len(set(groups)),
                  legacy_abstentions=old.count(None), validation=validation,
                  winner=winner, test=results)
    Path("results.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report))
    w, cutoff = models[winner]
    weights = dict(zip(vectorizer.get_feature_names_out(), zip(vectorizer.idf_, w)))
    export = dict(name=winner, cutoff=cutoff, weights=weights)
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", encoding="utf8") as out:
            for text, margin in zip(texts[test], held @ w - cutoff):
                out.write(json.dumps([text, margin]) + "\n")
    page = Path("template.html").read_text(encoding="utf8")
    Path("index.html").write_text(page.replace("__MODEL__", json.dumps(export, separators=(",", ":"))),
                                  encoding="utf8")


if __name__ == "__main__":
    run(sys.argv[1])

