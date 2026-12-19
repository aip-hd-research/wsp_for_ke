"""edit.json without own code: operations {"tensor", one of entry/row/col/all, one of set/add/scale}, applied in order, compiled to a dense delta.
V = name of a saved vector or [[scalar, name], ...]; row/col only for 2-dim, all only for 1-dim tensors."""
import json, math, re

import numpy as np

MAX_OPS = 200
MAX_BYTES = 64_000
NAME_RX = re.compile(r"^[A-Za-z0-9_]{1,32}$")
TARGETS = ("entry", "row", "col", "all")
ACTIONS = ("set", "add", "scale")


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def parse(text, shapes, writable, vectors):
    """-> (ops list or None, errors). shapes: name -> shape; writable(name) -> bool; vectors: name -> 1-d array."""
    errs = []
    if len(text.encode()) > MAX_BYTES:
        return None, [f"edit.json is larger than {MAX_BYTES} bytes"]
    try:
        ops = json.loads(text)
    except json.JSONDecodeError as ex:
        return None, [f"edit.json is not valid JSON ({ex.msg} at line {ex.lineno} column {ex.colno})"]
    if not isinstance(ops, list):
        return None, ["edit.json must be a JSON list of operations"]
    if len(ops) > MAX_OPS:
        return None, [f"{len(ops)} operations > {MAX_OPS} allowed"]
    out = []
    for k, op in enumerate(ops, 1):
        where = f"operation {k}"
        if not isinstance(op, dict):
            errs.append(f"{where}: must be a JSON object"); continue
        unknown = sorted(set(op) - {"tensor", *TARGETS, *ACTIONS})
        if unknown:
            errs.append(f"{where}: unknown key(s) {unknown}"); continue
        t = op.get("tensor")
        if not isinstance(t, str) or t not in shapes:
            errs.append(f"{where}: unknown tensor {t!r}"); continue
        if not writable(t):
            errs.append(f"{where}: tensor {t} is read-only"); continue
        tg = [x for x in TARGETS if x in op]; ac = [x for x in ACTIONS if x in op]
        if len(tg) != 1 or len(ac) != 1:
            errs.append(f"{where}: needs exactly one of {list(TARGETS)} and exactly one of {list(ACTIONS)}"); continue
        tg, ac, shp = tg[0], ac[0], shapes[t]
        if tg == "entry":
            idx = op["entry"]
            if not (isinstance(idx, list) and len(idx) == len(shp) and all(isinstance(i, int) and not isinstance(i, bool) for i in idx)):
                errs.append(f"{where}: 'entry' must be a list of {len(shp)} integer index(es) for {t} {list(shp)}"); continue
            if not all(0 <= i < n for i, n in zip(idx, shp)):
                errs.append(f"{where}: entry {idx} out of range for {t} {list(shp)}"); continue
            if ac == "scale" or not _num(op[ac]):
                errs.append(f"{where}: an entry takes 'set' or 'add' with a number"); continue
            out.append(dict(tensor=t, target="entry", index=tuple(idx), action=ac, value=float(op[ac]))); continue
        if tg in ("row", "col"):
            if len(shp) != 2:
                errs.append(f"{where}: {t} is 1-dim; use 'all' or 'entry'"); continue
            i = op[tg]; n = shp[0] if tg == "row" else shp[1]
            if not (isinstance(i, int) and not isinstance(i, bool) and 0 <= i < n):
                errs.append(f"{where}: {tg} index must be an integer in 0..{n - 1}"); continue
            length = shp[1] if tg == "row" else shp[0]
        else:
            if op["all"] is not True or len(shp) != 1:
                errs.append(f"{where}: 'all': true is only for 1-dim tensors"); continue
            i, length = None, shp[0]
        if ac == "scale":
            if not _num(op["scale"]):
                errs.append(f"{where}: 'scale' takes a number"); continue
            out.append(dict(tensor=t, target=tg, index=i, action="scale", value=float(op["scale"]))); continue
        v, used, e = vec_expr(op[ac], vectors, length, where)
        if e:
            errs.append(e); continue
        out.append(dict(tensor=t, target=tg, index=i, action=ac, value=v, uses=used))
    return (None if errs else out), errs


def vec_expr(expr, vectors, length, where):
    """-> (vector, [(scalar, name)], error)."""
    terms = [(1.0, expr)] if isinstance(expr, str) else expr
    if not isinstance(terms, list) or not terms:
        return None, None, f"{where}: a vector value is a saved name or a non-empty list of [scalar, name] pairs"
    acc, used = np.zeros(length, dtype=np.float64), []
    for tm in terms:
        if isinstance(expr, str):
            c, n = tm
        elif isinstance(tm, list) and len(tm) == 2 and _num(tm[0]) and isinstance(tm[1], str):
            c, n = tm
        else:
            return None, None, f"{where}: each term must be [scalar, name]"
        if n not in vectors:
            return None, None, f"{where}: no saved vector named {n!r}"
        x = vectors[n]
        if x.shape != (length,):
            return None, None, f"{where}: vector {n!r} has length {x.shape[0]}, this target needs {length}"
        acc += float(c) * x.astype(np.float64); used.append((float(c), n))
    if not np.isfinite(acc).all():
        return None, None, f"{where}: the value is not finite"
    return acc.astype(np.float32), used, None


def compile_ops(ops, original):
    """ops from parse(); original(name) -> np.ndarray (float32 copy of the tensor). -> {name: delta float32} (changed tensors only)."""
    cur, orig = {}, {}
    for op in ops:
        t = op["tensor"]
        if t not in cur:
            orig[t] = original(t); cur[t] = orig[t].copy()
        W = cur[t]
        if op["target"] == "entry":
            if op["action"] == "set":
                W[op["index"]] = op["value"]
            else:
                W[op["index"]] += op["value"]
            continue
        sl = (op["index"], slice(None)) if op["target"] == "row" else (slice(None), op["index"]) if op["target"] == "col" else (slice(None),)
        if op["action"] == "set":
            W[sl] = op["value"]
        elif op["action"] == "add":
            W[sl] += op["value"]
        else:
            W[sl] *= op["value"]
    deltas = {t: (cur[t] - orig[t]).astype(np.float32) for t in cur}
    return {t: d for t, d in deltas.items() if np.any(d != 0)}


def summary(ops):
    """Short, loggable description of the operations (no vector values)."""
    return [dict(tensor=o["tensor"], target=o["target"], index=list(o["index"]) if isinstance(o["index"], tuple) else o["index"],
                 action=o["action"], **({"value": o["value"]} if not isinstance(o["value"], np.ndarray) else {"uses": o["uses"]}))
            for o in ops]
