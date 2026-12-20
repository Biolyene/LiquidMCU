from liquidmcu import CfC
from array import array

model = CfC.load("cfc.lnn")
x = [0.12, 0.35, 0.76]
print(model.step(x, dt=0.01))
model.reset()
out = array("f", [0.0, 0.0])
model.step_into(array("f", x), 0.01, out)
print(out)
