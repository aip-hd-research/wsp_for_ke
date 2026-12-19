"""Numpy MLP (tanh hidden layers, linear output) with manual backprop and Adam; W has shape [out, in] as in torch.nn.Linear."""
import numpy as np

POLICY_SIZES = (500, 32, 32, 5)
VALUE_SIZES = (500, 32, 32, 1)
KEYS = ("W1", "b1", "W2", "b2", "W3", "b3")


def init_params(sizes, rng):
    """PyTorch nn.Linear default init: U(-1/sqrt(fan_in), 1/sqrt(fan_in))."""
    p = {}
    for i in range(len(sizes) - 1):
        fan_in, fan_out = sizes[i], sizes[i + 1]
        bound = 1.0 / np.sqrt(fan_in)
        p[f"W{i+1}"] = rng.uniform(-bound, bound, (fan_out, fan_in))
        p[f"b{i+1}"] = rng.uniform(-bound, bound, fan_out)
    return p


def forward(p, x, cache=False):
    """x: (N, in). Returns output (N, out) [and cache for backward]."""
    h1 = np.tanh(x @ p["W1"].T + p["b1"])
    h2 = np.tanh(h1 @ p["W2"].T + p["b2"])
    out = h2 @ p["W3"].T + p["b3"]
    if cache:
        return out, (x, h1, h2)
    return out


def backward(p, cache, dout):
    x, h1, h2 = cache
    g = {}
    g["W3"] = dout.T @ h2
    g["b3"] = dout.sum(0)
    dh2 = (dout @ p["W3"]) * (1 - h2 ** 2)
    g["W2"] = dh2.T @ h1
    g["b2"] = dh2.sum(0)
    dh1 = (dh2 @ p["W2"]) * (1 - h1 ** 2)
    g["W1"] = dh1.T @ x
    g["b1"] = dh1.sum(0)
    return g


def clip_grads(g, max_norm):
    norm = np.sqrt(sum(float((v ** 2).sum()) for v in g.values()))
    if norm > max_norm:
        s = max_norm / (norm + 1e-6)
        g = {k: v * s for k, v in g.items()}
    return g, norm


class Adam:
    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-5):
        self.lr, self.b1, self.b2, self.eps = lr, betas[0], betas[1], eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def save(p, path):
    np.savez(path, **{k: p[k] for k in KEYS})


def load(path):
    d = np.load(path)
    return {k: d[k].astype(np.float64) for k in KEYS}
