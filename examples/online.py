"""Run from examples with ../win64/micropython.exe online.py."""
from liquidmcu import CfC
model = CfC.load("cfc.lnn", online=True)
for i in range(50):
    # Replay the first frame. Keep the readout between episodes.
    model.reset()
    prediction = model.step([0.12, 0.35, 0.76], 0.01)
    loss = model.learn([0.3, -0.2], 0.08)
    if i in (0, 9, 49):
        print(i + 1, prediction, loss)
    if i == 0:
        first = loss
assert loss < first * 0.001
model.restart()
assert abs(model.step([0.12, 0.35, 0.76], 0.01)[0] - 0.12619124) < 2e-5
