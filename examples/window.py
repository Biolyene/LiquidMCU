import sys
sys.path.append(".")
from array import array
from liquidmcu import CfCWindow

with open("cfc.lnn", "rb") as f:
    t = CfCWindow(f.read(), 3, optimizer="adam", cache=True, clip=0.1)
x = array("f", [.2, -.1, .4, .3, .1, .5, -.2, .4, .2])
dt = array("f", [.01, .03, .02])
target = array("f", [.4, -.2, .3, .1, .2, .1])
print("CfC parameters", t.params, "scratch bytes", 4 * len(t.work),
      "persistent bytes", 4 * len(t.state))
for k in range(20):
    loss = t.train(x, dt, target, .002)
    if k == 0:
        first = loss
    if k in (0, 4, 9, 14, 19):
        print("window", k + 1, "loss", loss)
assert loss < first
t.reset()
assert t.state[0] == 0 and t.state[-1] > 0
t.restart()
assert t.state[-1] == 0
print("MicroPython Adam %.8f -> %.8f" % (first, loss))
