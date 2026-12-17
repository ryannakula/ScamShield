"""Recompute test decisions from exported weights and the cached encoder states."""
from pathlib import Path
import sys
import numpy as np
from benchmark import metrics
from inference import read
from lexical import predict, split, vectorize
from tune import forward

folder = Path(sys.argv[1])
texts, labels, _, _, test = split(folder)
x = np.load(folder / "states.npz")["x"][test]
params = [np.asarray(a, dtype=np.float32) for a in read("tuned.json")]
tuned = forward(x, params)[1]
tree = np.load(folder / "xgb.npy")[test]
full = predict(vectorize(texts[test]), read("lexical.json"))
report = read("tuning.json")
for name, scores in {"Full text":full, "Tree + full text":.6*tree+.4*full, "Tuned DistilBERT":tuned, "Tree + tuned":.75*tree+.25*tuned,
                     "Hybrid":.5*tree+.3*full+.2*tuned}.items():
    cutoff = report["validation"][name]["cutoff"]
    assert metrics(labels[test], scores>=cutoff) == report["test"][name]
print("Reproduced all five test confusion matrices from exported weights")
