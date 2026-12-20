# Copyright (c) 2026 TEE YOKKY
# SPDX-License-Identifier: MIT

"""MicroPython convenience layer. All numerical work runs through native lnn."""
import lnn


class CfC:
    magic = b"CFC1"

    def __init__(self, blob, online=False):
        if not isinstance(blob, bytes) or blob[:4] != self.magic:
            raise ValueError("wrong model kind")
        self._net = lnn.Network(blob, True) if online else lnn.Network(blob)

    @classmethod
    def load(cls, path, online=False):
        with open(path, "rb") as f:
            return cls(f.read(), online)

    def shape(self):
        return self._net.shape()

    def step(self, x, dt):
        return self._net.step(x, dt)

    def step_into(self, x, dt, y):
        self._net.step_into(x, dt, y)

    def learn(self, target, lr):
        return self._net.learn(target, lr)

    def restart(self):
        self._net.restart()

    def reset(self):
        self._net.reset()


class LTC(CfC):
    magic = b"LNN1"


class CfCTrainer:
    # One reusable arena. Use array('f') for x, dt and signal.
    def __init__(self, blob, max_steps):
        from array import array
        self.blob = bytearray(blob)
        size = lnn.cfc_train_size(self.blob, max_steps)
        self.work = array('f', (0.0 for _ in range(size)))
        self.params = (len(self.blob) - 12) // 4
        self.ready = False

    def backward(self, x, dt, signal, upstream=False):
        self.ready = False
        loss = lnn.cfc_backward(self.blob, x, dt, signal, self.work, upstream)
        self.ready = True
        return loss

    def apply(self, rate):
        if not self.ready:
            raise ValueError('call backward first')
        lnn.cfc_apply(self.blob, self.work, rate)
        self.ready = False

    def snapshot(self):
        return bytes(self.blob)


class CfCWindow:
    """Train one window per call. Carry hidden state until reset()."""
    def __init__(self, blob, max_steps, trainable="full", optimizer="sgd",
                 cache=False, clip=0.0):
        from array import array
        self.blob = bytearray(blob)
        self._limit = max_steps
        self._config = (("full", "readout", "cell", "cell_readout").index(trainable),
                        ("sgd", "momentum", "adam").index(optimizer), cache, clip)
        n, p, self.params = lnn.cfc_window_size(self.blob, max_steps, self._config)
        self._hidden = self.blob[6] + 256 * self.blob[7]
        self.work = array("f", (0.0 for _ in range(n)))
        self.state = array("f", (0.0 for _ in range(p)))

    def train(self, x, dt, signal, lr, upstream=False):
        if len(dt) > self._limit:
            raise ValueError("window too long")
        return lnn.cfc_train_window(self.blob, x, dt, signal, self.state,
                                    self.work, self._config, lr, upstream)

    def reset(self):
        for i in range(self._hidden):
            self.state[i] = 0.0

    def restart(self):
        for i in range(len(self.state)):
            self.state[i] = 0.0

    def snapshot(self):
        return bytes(self.blob)


class ActorCritic:
    """Continuous-action CfC. Replay rows are [s, applied_u, reward, discount, next_s]."""
    def __init__(self, blob, max_steps, natural=False, trainable=None,
                 optimizer="sgd", ridge=1e-5, cache=False, clip=0.0, seed=1):
        from array import array
        if trainable is None:
            trainable = "readout" if natural else "full"
        self.blob = bytearray(blob)
        self._limit = max_steps
        self.seed = seed
        train = (("full", "readout", "cell", "cell_readout").index(trainable),
                 ("sgd", "momentum", "adam").index(optimizer), cache, clip)
        self._config = (train, ridge, natural)
        self.row, nq, np, n = lnn.ac_size(self.blob, max_steps, self._config)
        self._hidden = self.blob[6] + 256 * self.blob[7]
        self.critic = array("f", (0. for _ in range(nq)))
        self.state = array("f", (0. for _ in range(np)))
        self.work = array("f", (0. for _ in range(n)))

    def train(self, rows, dt, lr):
        if len(dt) > self._limit:
            raise ValueError("batch too long")
        return lnn.ac_train(self.blob, rows, dt, self.critic, self.state,
                            self.work, self._config, lr)

    def explore(self, mean, radius, out):
        self.seed = lnn.ac_explore(self.seed, mean, radius, out)

    def reset(self):
        for i in range(self._hidden):
            self.state[i] = 0.

    def snapshot(self):
        return bytes(self.blob)
