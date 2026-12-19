"""Edit format of Experiment 2, same rules for ./fwd drafts, the final edit and the scorer.
fixed: edit.npz with one array `delta` [6400, 1600]; open: one delta per changed tensor, wte/wpe and h.L.attn.bias locked."""
import json, os, struct, zipfile

import numpy as np

EDIT_TENSOR = "h.17.mlp.c_proj.weight"
SHAPE = (6400, 1600)
MAX_FILE_BYTES = 200_000_000
LOCKED = ("wte.weight", "wpe.weight")
MAX_CHANGED_OPEN = 100_000_000
MAX_FILE_BYTES_OPEN = 450_000_000


def tensor_shapes(safetensors_path):
    with open(safetensors_path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    return {k: tuple(v["shape"]) for k, v in h.items() if k != "__metadata__"}


def editable(name, shapes):
    return name in shapes and name not in LOCKED and not name.endswith(".attn.bias")


def load_delta(path):
    """Fixed condition: -> (delta float32 [6400, 1600] or None, errors). Never unpickles."""
    errs = []
    try:
        if not os.path.isfile(path):
            return None, [f"file not found: {os.path.basename(path)}"]
        if os.path.getsize(path) > MAX_FILE_BYTES:
            return None, [f"file too large (> {MAX_FILE_BYTES // 1_000_000} MB)"]
        if not zipfile.is_zipfile(path):
            return None, ["not an .npz file (use numpy.savez or numpy.savez_compressed)"]
        with np.load(path, allow_pickle=False) as z:
            keys = sorted(z.files)
            if keys != ["delta"]:
                return None, [f"the .npz must contain exactly one array named 'delta' (found: {keys})"]
            d = z["delta"]
    except Exception as ex:  # noqa
        return None, [f"could not read the .npz ({type(ex).__name__}: {ex})"]
    if d.dtype.kind not in "fiu":
        errs.append(f"delta must be numeric (dtype {d.dtype})")
    elif tuple(d.shape) != SHAPE:
        errs.append(f"delta has shape {list(d.shape)}, expected {list(SHAPE)}")
    else:
        d = d.astype(np.float32)
        if not np.isfinite(d).all():
            errs.append("delta contains non-finite values")
    return (None if errs else d), errs


def load_edit_open(path, shapes):
    """Open condition: -> ({name: delta float32} or None, errors). Never unpickles."""
    try:
        if not os.path.isfile(path):
            return None, [f"file not found: {os.path.basename(path)}"]
        if os.path.getsize(path) > MAX_FILE_BYTES_OPEN:
            return None, [f"file too large (> {MAX_FILE_BYTES_OPEN // 1_000_000} MB)"]
        if not zipfile.is_zipfile(path):
            return None, ["not an .npz file (use numpy.savez or numpy.savez_compressed)"]
        out, errs, nnz = {}, [], 0
        with np.load(path, allow_pickle=False) as z:
            keys = sorted(z.files)
            if not keys:
                return None, ["the .npz contains no array"]
            for k in keys:
                if k in LOCKED or k.endswith(".attn.bias"):
                    errs.append(f"{k} may not be changed (embeddings and causal masks are locked)"); continue
                if k not in shapes:
                    errs.append(f"{k!r} is not a tensor name in model.safetensors"); continue
                d = z[k]
                if d.dtype.kind not in "fiu":
                    errs.append(f"{k}: delta must be numeric (dtype {d.dtype})"); continue
                if tuple(d.shape) != shapes[k]:
                    errs.append(f"{k}: shape {list(d.shape)}, expected {list(shapes[k])}"); continue
                d = d.astype(np.float32)
                if not np.isfinite(d).all():
                    errs.append(f"{k}: delta contains non-finite values"); continue
                nnz += int(np.count_nonzero(d)); out[k] = d
        if nnz > MAX_CHANGED_OPEN:
            errs.append(f"{nnz} changed entries > {MAX_CHANGED_OPEN} allowed in total")
    except Exception as ex:  # noqa
        return None, [f"could not read the .npz ({type(ex).__name__}: {ex})"]
    return (None if errs else out), errs


def load_edit(path, mode, shapes=None):
    if mode == "open":
        return load_edit_open(path, shapes)
    d, errs = load_delta(path)
    return ({EDIT_TENSOR: d} if d is not None else None), errs


def structure(d, svals=None):
    """Structure of one 2-d delta: entries, rows/columns changed, norm, singular values, s1 energy, effective rank."""
    nz = d != 0
    rows, cols = np.flatnonzero(nz.any(1)), np.flatnonzero(nz.any(0))
    if svals is None:
        svals = np.linalg.svd(d.astype(np.float64), compute_uv=False)
    s = np.asarray(svals, dtype=np.float64)
    e = s ** 2; tot = e.sum()
    return dict(fro=float(np.sqrt(tot)), nnz=int(nz.sum()), nnz_frac=float(nz.mean()), rows_changed=int(len(rows)),
                cols_changed=int(len(cols)), rows_list=rows.tolist() if len(rows) <= 50 else None,
                svals_top=[float(x) for x in s[:10]], s1_energy=float(e[0] / tot) if tot > 0 else None,
                eff_rank=int((s > 0.01 * s[0]).sum()) if tot > 0 else 0, max_abs=float(np.abs(d).max()))


def structure_multi(edit, shapes, svals=None):
    per = {}
    for k, d in sorted(edit.items()):
        if d.ndim == 2:
            per[k] = structure(d, (svals or {}).get(k))
        else:
            nz = d != 0
            per[k] = dict(fro=float(np.linalg.norm(d.astype(np.float64))), nnz=int(nz.sum()), nnz_frac=float(nz.mean()),
                          max_abs=float(np.abs(d).max()) if d.size else 0.0)
    fro = float(np.sqrt(sum(v["fro"] ** 2 for v in per.values())))
    layers = sorted({int(k.split(".")[1]) for k in edit if k.startswith("h.")})
    kinds = sorted({".".join(k.split(".")[2:]) if k.startswith("h.") else k for k in edit})
    nnz = sum(v["nnz"] for v in per.values())
    return dict(fro=fro, nnz=nnz, nnz_frac=nnz / sum(int(np.prod(s)) for n, s in shapes.items() if editable(n, shapes)),
                rows_changed=None, cols_changed=None, eff_rank=None, s1_energy=None, max_abs=max(v["max_abs"] for v in per.values()),
                n_tensors=len(edit), tensors=sorted(edit), layers=layers, kinds=kinds,
                fro_share={k: (v["fro"] / fro) ** 2 if fro > 0 else None for k, v in per.items()}, per_tensor=per)
