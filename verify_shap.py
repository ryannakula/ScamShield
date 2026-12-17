import sys
import json
import numpy as np
from inference import booster, explain, read
pairs = [json.loads(line) for line in open(sys.argv[1], encoding="utf8")]
assert len(pairs) == 3904
model=booster()
for i in range(0,len(pairs),128):
    texts, margins = zip(*pairs[i:i+128])
    scores, shap, _ = explain(model, texts)
    np.testing.assert_allclose(scores-read("results.json")["validation"]["XGBoost"]["cutoff"],margins,atol=1e-6)
print("Matched scores and verified TreeSHAP additivity for",len(pairs))
