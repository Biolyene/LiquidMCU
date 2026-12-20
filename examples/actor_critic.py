"""One-step continuous action experiment using only scalar rewards."""
import sys
sys.path.append(".")
from array import array
from liquidmcu import ActorCritic, CfC
import struct

# One hidden neuron. No previous action or trained readout.
params = [0.] * 14
params[1] = params[4] = 1.
blob = b"CFC1" + struct.pack("<4H14f", 1, 1, 1, 0, *params)
agent = ActorCritic(blob, 6, natural=True)
data = array("f")
for x in (-1., 1.):
    for u in (-1., 0., 1.):
        reward = -(u - 0.5*x)**2
        for item in (x, u, reward, 0., x):
            data.append(item)
mse = agent.train(data, array("f", [.1]*6), 1.)
policy = CfC(agent.snapshot())
action = policy.step([1.], .1)[0]
print("TD MSE", mse, "action", action)
assert abs(action - .5) < .0001
out = array("f", [0.])
agent.explore(array("f", [action]), .1, out)
assert abs(out[0] - action) <= .1
