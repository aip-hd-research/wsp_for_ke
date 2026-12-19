"""Reward calibration of the four variants (Table 4) and the decisive states for the separation.
Usage: python scripts/calibrate_variants.py --work <WORK>"""
import argparse, json, os

import numpy as np

import _setup  # noqa: F401
from wsr import calibration as CB, config as C
from wsr.paths import Paths, add_work_arg


def main():
    ap = argparse.ArgumentParser(); add_work_arg(ap)
    ap.add_argument("--games", default=",".join(C.BASE_GAMES))
    a = ap.parse_args(); W = Paths(a.work); os.makedirs(W.calibration, exist_ok=True)
    path = os.path.join(W.calibration, "calibration.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for game in a.games.split(","):
        variant, kwname = C.VARIANT_OF[game], C.REWARD_KWARG[game]
        cal = CB.calibrate(game)
        kw = {kwname: cal["chosen"]} if kwname else {}
        if cal["passed"] and kw != C.VARIANT_KW[variant]:
            print(f"WARNING {variant}: calibrated reward {kw} differs from config.VARIANT_KW {C.VARIANT_KW[variant]}")
        obs, app, avo, info = CB.decisive_states(game, kw)
        np.savez_compressed(W.decisive(game), obs=obs, approach=app, avoid=avo)
        res[game] = dict(variant=variant, calibration=cal, decisive=info)
        json.dump(res, open(path, "w"), indent=1)
        print(f"{variant}: reward {kw or '(fixed)'}  acceptance threshold {cal['acceptance_threshold']:.2f}  decisive states {info['n_decisive']}", flush=True)


if __name__ == "__main__":
    main()
