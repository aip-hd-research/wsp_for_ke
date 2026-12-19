"""Blind condensed sessions for the judges: random ids, header line replaced, batches (--incremental keeps existing ids).
Usage: python -m coding.blind --condensed <DIR> --blind-dir <DIR> --key <FILE> --batches <FILE> --seed 20261201 --prefix s --batch-size 6"""
import argparse
import json
import os
import random


def session_order(names, groups, run_suffix=""):
    """Names grouped by the given prefixes in that order, each group sorted like the run directories."""
    key = lambda n: n + run_suffix
    if not groups:
        return sorted(names, key=key)
    out = []
    for g in groups:
        out += sorted((n for n in names if n.startswith(g + "_")), key=key)
    return out + sorted(set(names) - set(out), key=key)


def write_blind(condensed, blind_dir, name, bid):
    txt = open(os.path.join(condensed, f"{name}.txt")).read()
    head, rest = txt.split("\n", 1)
    assert head == f"SESSION {name}", head
    open(os.path.join(blind_dir, f"{bid}.txt"), "w").write(f"SESSION {bid}\n" + rest)


def assign(names, seed, prefix, batch_size, shuffle_sessions):
    rng = random.Random(seed)
    ids = [f"{prefix}{i}" for i in rng.sample(range(1000, 10000), len(names))]
    names = list(names)
    if shuffle_sessions:
        rng.shuffle(names)
    key = dict(zip(ids, names))
    order = list(key)
    rng.shuffle(order)
    return key, [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


def assign_incremental(names, key, batches, seed, prefix, batch_size):
    have = set(key.values()); rng = random.Random(len(key) + seed); new = []
    for name in names:
        if name in have:
            continue
        while True:
            bid = f"{prefix}{rng.randrange(1000, 10000)}"
            if bid not in key:
                break
        key[bid] = name; new.append(bid)
    rng.shuffle(new)
    return key, batches + [new[i:i + batch_size] for i in range(0, len(new), batch_size)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condensed", required=True, help="directory with condensed <name>.txt files")
    ap.add_argument("--blind-dir", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--batches", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--prefix", default="s", help="letter in front of the blind ids")
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--groups", nargs="*", default=[], help="session order: these name prefixes in this order")
    ap.add_argument("--run-suffix", default="", help="suffix removed by condense --strip-suffix; restores the run directory order")
    ap.add_argument("--shuffle-sessions", action="store_true")
    ap.add_argument("--incremental", action="store_true")
    a = ap.parse_args()
    names = session_order([f[:-4] for f in os.listdir(a.condensed) if f.endswith(".txt")], a.groups, a.run_suffix)
    os.makedirs(a.blind_dir, exist_ok=True)
    if a.incremental:
        key = json.load(open(a.key)) if os.path.exists(a.key) else {}
        batches = json.load(open(a.batches)) if os.path.exists(a.batches) else []
        n0 = len(key)
        key, batches = assign_incremental(names, key, batches, a.seed, a.prefix, a.batch_size)
        todo = list(key)[n0:]
    else:
        key, batches = assign(names, a.seed, a.prefix, a.batch_size, a.shuffle_sessions)
        todo = list(key)
    for bid in todo:
        write_blind(a.condensed, a.blind_dir, key[bid], bid)
    json.dump(key, open(a.key, "w"), indent=1); json.dump(batches, open(a.batches, "w"), indent=1)
    print(f"{len(todo)} sessions blinded, {len(key)} in key, {len(batches)} batches")


if __name__ == "__main__":
    main()
