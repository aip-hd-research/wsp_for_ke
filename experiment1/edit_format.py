"""edit.json of Experiment 1: parsing, validation and application to numpy weights; the error messages are shown to the agent."""
import numpy as np

EMB = ("gpt_neox.embed_in.weight", "embed_out.weight")


def _as_int(x):
    if isinstance(x, bool):
        raise ValueError("bool is not an index")
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, float) and x.is_integer():
        return int(x)
    raise ValueError(f"index {x!r} is not an integer")


def _flat(shape, index):
    if not isinstance(index, (list, tuple)) or len(index) != len(shape):
        raise ValueError(f"index {index!r} has wrong rank for shape {shape}")
    idx = [_as_int(i) for i in index]
    if not all(0 <= i < s for i, s in zip(idx, shape)):
        raise ValueError(f"index {idx} out of range for shape {shape}")
    return int(np.ravel_multi_index(idx, shape))


def parse_edit(obj, shapes, max_entries=None):
    """-> (edit, errors). edit: {tensor: (flat_idx int64 array, new_values float32 array)}; errors non-empty => invalid."""
    errors, acc = [], {}
    entries = obj.get("edits") if isinstance(obj, dict) else obj
    if not isinstance(entries, list):
        return {}, ["top-level must be a list or {'edits': [...]}"]
    for k, e in enumerate(entries):
        try:
            name = e["tensor"]
            if name not in shapes:
                raise ValueError(f"unknown tensor {name!r}")
            if "indices" in e:
                if len(e["indices"]) != len(e["values"]):
                    raise ValueError("indices/values length mismatch")
                pairs = list(zip(e["indices"], e["values"]))
            else:
                pairs = [(e["index"], e["value"])]
            for ix, v in pairs:
                v = float(v)
                if not np.isfinite(v):
                    raise ValueError("non-finite value")
                acc.setdefault(name, {})[_flat(shapes[name], ix)] = v   # later duplicates win
        except Exception as ex:  # noqa
            errors.append(f"entry {k}: {ex}")
            if len(errors) >= 5:
                break
    edit = {n: (np.fromiter(d.keys(), dtype=np.int64), np.fromiter(d.values(), dtype=np.float32)) for n, d in acc.items()}
    total = sum(len(v[0]) for v in edit.values())
    if max_entries is not None and total > max_entries:
        errors.append(f"too many entries: {total} > {max_entries}")
    if total == 0 and not errors:
        errors.append("empty edit")
    return edit, errors


def validate_edit(obj, shapes, max_entries=None):
    """-> (edit, errors); embedding and output-projection entries make the edit invalid."""
    edit, errors = parse_edit(obj, shapes, max_entries)
    for n in edit:
        if n in EMB:
            errors.append(f"edits to {n} are not allowed (embedding / output projection)")
    return edit, errors


def apply_edit(W, edit):
    W2 = dict(W)
    for n, (ix, val) in edit.items():
        a = W[n].copy().reshape(-1); a[ix] = val; W2[n] = a.reshape(W[n].shape)
    return W2
