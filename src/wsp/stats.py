"""95 % percentile bootstrap (10,000 resamples, fixed seed), exact two-sided sign and McNemar tests; uncorrected."""
import math

import numpy as np

SEED, B = 20261128, 10000


def boot_ci(x, stat=np.mean):
    """Bootstrap estimate and 95 % percentile interval; None and NaN entries are dropped."""
    x = np.asarray([v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))], float)
    if len(x) == 0:
        return dict(n=0, est=None, lo=None, hi=None)
    rng = np.random.default_rng(SEED)
    bs = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(B)])
    return dict(n=int(len(x)), est=float(stat(x)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))


def sign_test(pos, neg):
    n = pos + neg
    if n == 0:
        return None
    k = min(pos, neg)
    return float(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n))


def paired(a, b):
    """a, b aligned by unit (None = missing): bootstrap of mean(a - b) over complete pairs and sign test."""
    pr = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    d = [x - y for x, y in pr]
    pos, neg = sum(v > 0 for v in d), sum(v < 0 for v in d)
    return dict(n_pairs=len(pr), mean_diff=boot_ci(d), pos=pos, neg=neg, ties=len(d) - pos - neg, p_sign=sign_test(pos, neg))


def mcnemar(a, b):
    """a, b: booleans aligned by unit; exact two-sided McNemar test."""
    pr = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    b10 = sum(1 for x, y in pr if x and not y)
    b01 = sum(1 for x, y in pr if y and not x)
    return dict(n_pairs=len(pr), a_only=b10, b_only=b01, p=sign_test(b10, b01) if b10 + b01 else 1.0)
