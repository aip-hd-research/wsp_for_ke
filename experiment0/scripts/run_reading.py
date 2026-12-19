"""Reading runs: every model reads every network once (Claude Code CLI, no tools).
Usage: python scripts/run_reading.py --work <WORK> --set {main|control} {plan|run} [--models ...]"""
import argparse, json, os

import _setup  # noqa: F401
from wsr import config as C, reading as R
from wsr.paths import Paths, add_work_arg


def items(W, which):
    out = []
    if which == "main":
        for v, xs in json.load(open(os.path.join(W.selection, "selection.json"))).items():
            for x in xs:
                d = os.path.join(W.selection, "networks", f"{v}_s{x['seed']}")
                for cond in ("variant", "twin"):
                    out.append(dict(variant=v, game=x["game"], seed=x["seed"], rank=x["rank"], condition=cond,
                                    separation=x["separation"], text=open(os.path.join(d, f"{cond}.txt")).read()))
    else:
        for c in json.load(open(os.path.join(W.control, "controls.json")))["controls"]:
            d = os.path.join(W.control, "networks", f"{c['game']}_s{c['seed']}")
            out.append(dict(variant=c["variant"], game=c["game"], seed=c["seed"], rank=c["rank"], condition="control",
                            text=open(os.path.join(d, "control.txt")).read()))
    return out


def main():
    ap = argparse.ArgumentParser(); add_work_arg(ap)
    ap.add_argument("--set", choices=["main", "control"], default="main")
    ap.add_argument("cmd", choices=["plan", "run"])
    ap.add_argument("--models", default="", help="comma-separated model labels (default: all)")
    a = ap.parse_args(); W = Paths(a.work)
    d = os.path.join(W.reading, a.set); man = os.path.join(d, "manifest.json"); nets = os.path.join(d, "nets")
    os.makedirs(d, exist_ok=True)
    if a.cmd == "plan":
        m = R.plan(man, nets, items(W, a.set), C.MODELS)
        print(f"{len(m['networks'])} networks, {len(m['entries'])} entries")
    else:
        R.run_all(man, nets, os.path.join(d, "raw"), [x.strip() for x in a.models.split(",")] if a.models else None)


if __name__ == "__main__":
    main()
