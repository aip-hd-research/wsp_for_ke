"""Exact tests used in the Preliminary Study."""
import math


def binom_tail(n, k):
    """P(Binomial(n, 1/2) >= k)."""
    return sum(math.comb(n, i) for i in range(max(k, 0), n + 1)) / 2 ** n if n else 1.0


def sign_test(ds):
    """Exact one-sided sign test on paired differences in {-1, 0, 1}, ties dropped."""
    nz = [d for d in ds if d != 0]; S = sum(ds); n = len(nz)
    return dict(S=S, n_pairs=len(ds), n_nonzero=n, p=binom_tail(n, (S + n + 1) // 2) if n else 1.0)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)
