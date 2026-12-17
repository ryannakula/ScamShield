"""Compare tree models with the previous SVM on identical description splits."""
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from benchmark import load, metrics

PATTERNS = {
    "Digits": r"[0-9]", "Uppercase letters": "[A-Z]", "Exclamations": "!",
    "Currency signs": "[$£€₹]", "Email markers": "@", "Links": r"https?://|www\.",
    "Question marks": r"\?", "Commas": ",", "Colons": ":", "Hash signs": "#",
    "Periods": r"\.", "Hyphens": "-", "Long uppercase runs": "[A-Z]{4,}",
    "Payment language": "payment|deposit|transfer|cash|fee|earn",
    "Urgency": "immediate|urgent|today|asap",
    "Contact language": "contact|call|email|whatsapp|telegram",
}
SHAPE = ["Word count", "Unique words", "Unique percentage", "Mean length x10"] + list(PATTERNS)


def shape(text):
    words = re.findall("[a-z]+", text.lower())
    n = max(1, len(words))
    unique = len(set(words))
    return [len(words), unique, 100*unique//n, 10*sum(map(len, words))//n] + [
        len(re.findall(p, text if "[A-Z]" in p else text.lower())) for p in PATTERNS.values()]


def choose(y, scores):
    p, r, thresholds = precision_recall_curve(y, scores)
    f2 = 5*p*r / np.maximum(4*p+r, 1e-15)
    valid = np.where(p[:-1] >= 0.45, f2[:-1], -1)
    i = int(np.argmax(valid if valid.max() >= 0 else f2[:-1]))
    return dict(cutoff=float(thresholds[i]), f2=float(f2[i]),
                **metrics(y, scores >= thresholds[i]))


def run(path):
    texts, y, groups, digest = load(path)
    previous = json.loads(Path("baseline.json").read_text())
    assert digest == previous["csv_sha256"]
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    test, val, *rest = [idx for _, idx in cv.split(texts, y, groups)]
    train = np.concatenate(rest)
    vector = CountVectorizer(binary=True, min_df=10, ngram_range=(1, 2),
                             token_pattern=r"[a-z]+", dtype=np.float32)
    selector = SelectKBest(chi2, k=1200)
    selector.fit(vector.fit_transform(texts[train]), y[train])
    terms = vector.get_feature_names_out()[selector.get_support()].tolist()
    bow = selector.transform(vector.transform(texts)).toarray()
    x = np.column_stack((bow, np.array([shape(t) for t in texts], dtype=np.float32)))
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=14,
            min_samples_leaf=3, class_weight="balanced_subsample", random_state=42, n_jobs=3),
        "XGBoost": XGBClassifier(n_estimators=180, max_depth=5, learning_rate=.09,
            min_child_weight=3, scale_pos_weight=5, colsample_bytree=.75,
            tree_method="hist", base_score=.5, random_state=42, n_jobs=3),
    }
    validation = {}
    for name, clf in models.items():
        clf.fit(x[train], y[train])
        validation[name] = choose(y[val], clf.predict_proba(x[val])[:, 1])
        print(name, validation[name], flush=True)
    winner = max(validation, key=lambda n: (validation[n]["precision"] >= .45, validation[n]["f2"]))
    results = {"Previous SVM": previous["test"]["Linear SVM"]}
    for name, clf in models.items():
        scores = clf.predict_proba(x[test])[:, 1]
        results[name] = metrics(y[test], scores >= validation[name]["cutoff"])
    report = dict(csv_sha256=digest, sizes=previous["sizes"], validation=validation,
                  winner=winner, test=results)
    Path("results.json").write_text(json.dumps(report, indent=2))
    print(results, flush=True)
    clf = models[winner]
    cutoff = validation[winner]["cutoff"]
    models["XGBoost"].save_model("booster.json")
    Path("terms.json").write_text(json.dumps(terms))
    np.save(Path(path).parent / "xgb.npy", models["XGBoost"].predict_proba(x)[:, 1])
    save(clf, terms, winner, cutoff)
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", encoding="utf8") as out:
            for text, score in zip(texts[test], clf.predict_proba(x[test])[:, 1]):
                out.write(json.dumps([text, float(score)-cutoff]) + "\n")


def save(clf, terms, name, cutoff):
    # Each split stores feature, first integer routed right, left and right.
    def boost(node):
        if "leaf" in node:
            return node["leaf"]
        left, right = node["children"]
        assert left["nodeid"] == node["yes"]
        return [int(node["split"][1:]), int(node["split_condition"]), boost(left), boost(right)]

    def forest(t, i=0):
        if t.children_left[i] < 0:
            return float(t.value[i, 0, 1] / t.value[i, 0].sum())
        return [int(t.feature[i]), int(t.threshold[i])+1,
                forest(t, t.children_left[i]), forest(t, t.children_right[i])]

    if name == "XGBoost":
        trees = [boost(json.loads(t)) for t in clf.get_booster().get_dump(dump_format="json")]
    else:
        trees = [forest(t.tree_) for t in clf.estimators_]
    payload = dict(name=name, cutoff=cutoff, terms=terms, shape=SHAPE,
                   patterns=list(PATTERNS.values()), trees=trees)
    Path("model.json").write_text(json.dumps(payload, separators=(",", ":")))
    render()


def render():
    page = Path("template.html").read_text(encoding="utf8")
    Path("index.html").write_text(page.replace("__MODEL__", Path("model.json").read_text()),
                                  encoding="utf8")


if __name__ == "__main__":
    run(sys.argv[1])


