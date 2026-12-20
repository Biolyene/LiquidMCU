# Run inside examples/ with the v0.3 MicroPython binary.
import sys
sys.path.append(".")
from array import array
from liquidmcu import CfC, LTC

def invalid(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected a rejected update")

for kind, path, x in [(CfC, "cfc.lnn", [.12, .35, .76]), (LTC, "model.lnn", [.5])]:
    ref = kind.load(path)
    net = kind.load(path, online=True)
    y = ref.step(x, .01)
    target = [.4] * len(y)
    invalid(lambda: ref.learn(target, .08))
    invalid(lambda: net.learn(target, .08))
    buf = array('f', [0.] * len(y))
    net.step_into(array('f', x), .01, buf)
    assert list(buf) == y
    invalid(lambda: net.learn(target, 0))
    invalid(lambda: net.learn([], .08))
    loss = net.learn(target, .08)
    assert loss > 0
    invalid(lambda: net.learn(target, .08))
    net.reset()
    assert net.step(x,.01) != y
    assert net.learn(target, .08) < loss
    net.restart()
    assert net.step(x,.01) == y
print("MicroPython online CfC + LTC passed")
