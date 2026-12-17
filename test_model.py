import json
import unittest
from model import ROOT, rows, train, predict, evaluate, tokens


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.data = rows("train.csv")
        self.model = train(self.data)

    def test_unknown(self):
        for text in ["", "123", "unseenword", "你好"]:
            self.assertIsNone(predict(self.model, text))

    def test_examples(self):
        self.assertEqual(predict(self.model, "PAY a refundable deposit!"), 1)
        self.assertEqual(predict(self.model, "Build Python dashboards"), 0)

    def test_disjoint(self):
        training = {tuple(tokens(t)) for _, t in self.data}
        for _, text in rows("test.csv"):
            self.assertNotIn(tuple(tokens(text)), training)

    def test_regression(self):
        self.assertEqual(evaluate(self.model, rows("test.csv")),
                         dict(TP=5, FP=3, TN=3, FN=1))

    def test_export(self):
        page = (ROOT / "index.html").read_text(encoding="utf8")
        expected = (ROOT / "template.html").read_text(encoding="utf8")
        before, after = expected.split("__MODEL__")
        self.assertTrue(page.startswith(before) and page.endswith(after))
        export = json.loads(page[len(before):-len(after)])
        report = json.loads((ROOT / "results.json").read_text())
        self.assertEqual(export["name"], report["winner"])
        self.assertEqual(len(export["terms"]), 1200)
        self.assertEqual(report["winner"], max(report["validation"],
                         key=lambda name: report["validation"][name]["f2"]))
        self.assertEqual(len(export["trees"]), 180)
        self.assertEqual(export["cutoff"], report["validation"][export["name"]]["cutoff"])
        self.assertEqual(len(export["shape"]), 20)
        for row in report["test"].values():
            self.assertEqual(row["tp"] + row["fn"], 161)
            self.assertEqual(row["tn"] + row["fp"], 3743)
