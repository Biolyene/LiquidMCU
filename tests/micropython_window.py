# Run in examples/ with the bundled MicroPython executable.
import sys
sys.path.append(".")
from array import array
from liquidmcu import CfCWindow

with open("cfc.lnn","rb") as f:
    blob = f.read()
x = array("f", [.2, -.1, .4, .3, .1, .5])
dt = array("f", [.01, .02])
y = array("f", [.4, -.2, .3, .1])
for scope, count in (("full",578), ("readout",18), ("cell",416), ("cell_readout",434)):
    for opt in ("sgd", "momentum", "adam"):
        a = CfCWindow(blob, 2, scope, opt)
        b = CfCWindow(blob, 2, scope, opt, True)
        assert a.params == b.params == count
        for _ in range(3):
            assert a.train(x,dt,y,.001,True) == b.train(x,dt,y,.001,True)
        assert a.snapshot() == b.snapshot()
        assert bytes(a.state) == bytes(b.state)
        before = (a.snapshot(), bytes(a.state))
        for bad in (array("f", [.01, .02, .03]), array("f",[.01, 0.])):
            try:
                a.train(x,bad,y,.001)
                raise AssertionError("accepted invalid window")
            except ValueError:
                pass
            assert before == (a.snapshot(), bytes(a.state))
print("MicroPython passed 4 selections x 3 optimizers, cache parity and rollback")
