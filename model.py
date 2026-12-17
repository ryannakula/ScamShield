"""Train a multinomial Naive Bayes model and package an offline demo."""
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig") as file:
        return [(int(r["label"]), r["text"]) for r in csv.DictReader(file)]


def tokens(text):
    return re.findall("[a-z]+", text.lower())


def train(data):
    counts = [Counter(), Counter()]
    docs = Counter()
    for label, text in data:
        docs[label] += 1
        counts[label].update(tokens(text))
    vocabulary = sorted(counts[0] | counts[1])
    totals = [sum(c.values()) + len(vocabulary) for c in counts]

    def likelihood(i, word):
        return (counts[i][word] + 1) / totals[i]

    weights = {w: math.log(likelihood(1, w) / likelihood(0, w)) for w in vocabulary}
    return dict(bias=math.log(docs[1] / docs[0]), weights=weights)


def predict(model, text):
    values = [model["weights"][w] for w in tokens(text) if w in model["weights"]]
    if not values:
        return None
    return int(model["bias"] + sum(values) > 0)


def evaluate(model, data):
    results = Counter()
    for label, text in data:
        guess = predict(model, text)
        key = "unknown" if guess is None else ("TN", "FP", "FN", "TP")[2*label + guess]
        results[key] += 1
        if guess != label:
            print(key, text)
    return results


if __name__ == "__main__":
    model = train(rows("train.csv"))
    print(evaluate(model, rows("test.csv")))
    page = (ROOT / "template.html").read_text(encoding="utf8")
    (ROOT / "index.html").write_text(page.replace("__MODEL__", json.dumps(model)), encoding="utf8")
