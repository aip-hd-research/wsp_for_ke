"""Text export of a policy MLP (network.txt shown to the reader): per tensor a header, then lines "[i, a:b] v_a ... v_(b-1)".
Fixed-point values with D decimals ("-0.00" -> "0.00"); layer-1 input j = channel*100 + row*10 + col."""
import re
import numpy as np

from . import mlp

LAYERS = [("layer1_weight", "W1"), ("layer1_bias", "b1"), ("layer2_weight", "W2"),
          ("layer2_bias", "b2"), ("layer3_weight", "W3"), ("layer3_bias", "b3")]
BLOCK = 100


def round_params(p, decimals):
    out = {}
    for k, v in p.items():
        r = np.round(v, decimals)
        r[r == 0] = 0.0
        out[k] = r
    return out


def _fmt(vals, d):
    s = [f"{x:.{d}f}" for x in vals]
    neg0 = "-" + "0." + "0" * d
    return " ".join("0." + "0" * d if t == neg0 else t for t in s)


def to_text(p, decimals=2):
    p = round_params(p, decimals)
    lines = []
    for name, k in LAYERS:
        v = p[k]
        if v.ndim == 2:
            n_out, n_in = v.shape
            lines.append(f"{name} [{n_out} x {n_in}]")
            blk = BLOCK if n_in > BLOCK else n_in
            for i in range(n_out):
                for a in range(0, n_in, blk):
                    lines.append(f"[{i}, {a}:{a+blk}] " + _fmt(v[i, a:a + blk], decimals))
        else:
            lines.append(f"{name} [{v.shape[0]}]")
            lines.append(_fmt(v, decimals))
    return "\n".join(lines) + "\n"


def from_text(txt):
    p, cur, shape = {}, None, None
    names = dict(LAYERS)
    for line in txt.strip().splitlines():
        m = re.match(r"^(layer\d_(?:weight|bias)) \[(\d+)(?: x (\d+))?\]$", line)
        if m:
            cur = names[m.group(1)]
            shape = (int(m.group(2)), int(m.group(3))) if m.group(3) else (int(m.group(2)),)
            p[cur] = np.full(shape, np.nan)
            continue
        m = re.match(r"^\[(\d+), (\d+):(\d+)\] (.*)$", line)
        if m:
            i, a, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
            p[cur][i, a:b] = [float(x) for x in m.group(4).split()]
        else:
            p[cur][:] = [float(x) for x in line.split()]
    assert all(not np.isnan(v).any() for v in p.values())
    return p


def permute_trained(p, p0, rng, tol):
    """Permute the trained entries (|p - p0| > tol) within each tensor; returns (params, trained share per tensor)."""
    q, frac = {}, {}
    for k in mlp.KEYS:
        v = p[k].copy(); moved = np.abs(p[k] - p0[k]) > tol
        v[moved] = rng.permutation(v[moved]); q[k] = v; frac[k] = float(moved.mean())
    return q, frac
