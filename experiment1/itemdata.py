"""Loading the frozen item files of Experiment 1 (SHA256 checked against config.ITEMS_SHA256)."""
import hashlib, json, os

import config as C


def frozen(name, key=None):
    p = os.path.join(C.ITEMS_DIR, name)
    want = C.ITEMS_SHA256.get(key)
    if want:
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        assert h == want, f"{p}: SHA256 {h} differs from the frozen {want}"
    return p


def load_items():
    return {it["n"]: it for it in map(json.loads, open(frozen(C.ITEMS_FILE, "items")))}


def load_reserves():
    return [json.loads(l) for l in open(frozen(C.RESERVES_FILE))]
