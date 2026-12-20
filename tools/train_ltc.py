"""Fit a linear readout for a fixed LTC reservoir on synthetic low-pass data."""
import json
from pathlib import Path

import numpy as np
from export_ltc import export

rng = np.random.default_rng(42)
h, steps = 8, 3
leak = np.geomspace(0.6, 12, h)
a = np.ones(h) * 5
bias = rng.uniform(-1, 1, h)
wx = rng.uniform(-3, 3, (h, 1))
wh = rng.normal(0, 0.25, (h, h))


def dataset(count):
    state = np.zeros((count, h))
    target = np.zeros((count, 1))
    features, labels = [], []
    for t in range(100):
        if t % 8 == 0:
            x = rng.uniform(-1, 1, (count, 1))
        dt = rng.uniform(.01, .08, (count, 1))
        target += (x-target) * (1-np.exp(-dt/.25))
        for _ in range(steps):
            f = 1 / (1 + np.exp(-(x @ wx.T + state @ wh.T + bias)))
            state = (state + dt/steps*f*a) / (1 + dt/steps*(leak+f))
        features.append(state.copy())
        labels.append(target.copy())
    return np.vstack(features), np.vstack(labels)


x, y = dataset(128)
wy = np.linalg.lstsq(x, y, rcond=None)[0].T
test, truth = dataset(32)
print("held-out RMSE (float64)", np.sqrt(np.mean((test @ wy.T - truth)**2)))
model = dict(substeps=steps, leak=leak.tolist(), a=a.tolist(), bias=bias.tolist(),
             wx=wx.tolist(), wh=wh.tolist(), wy=wy.tolist(), by=[0.0])
path = Path(__file__).resolve().parents[1] / "examples" / "model"
path.with_suffix(".json").write_text(json.dumps(model, indent=2)+"\n", encoding="utf8")
export(model, path)

