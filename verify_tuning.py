"""Numerical checks for the final LayerNorm fine-tuning step."""
import numpy as np
from tune import forward, gradient, select

rng = np.random.default_rng(1)
x = rng.normal(size=(12, 8))
y = np.arange(len(x)) % 2
params = [rng.normal(size=i) for i in [8, 8, 8, 1]]


def loss():
    _, p = forward(x, params)
    return -np.mean(8*y*np.log(p) + (1-y)*np.log1p(-p))


for p, g in zip(params, gradient(x, y, params)):
    for i in range(len(p)):
        orig = p[i]
        p[i] = orig+1e-5
        plus = loss()
        p[i] = orig-1e-5
        minus = loss()
        p[i] = orig
        np.testing.assert_allclose(g[i], (plus-minus)/2e-5, atol=1e-6)

scores = np.array([.9,.9,.8,.7])
assert select(np.array([0,1,1,0]), scores, 0) > 1
assert select(np.array([0,1,1,0]), scores, 1) == .8
print("Passed gradient and threshold tie checks")
