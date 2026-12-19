"""Random and scripted baselines of the four base games and their acceptance thresholds.
Usage: python scripts/baselines.py --work <WORK>"""
import argparse, json, os

import _setup  # noqa: F401
from wsr import config as C, envs as E, policies as P
from wsr.paths import Paths, add_work_arg


def main():
    ap = argparse.ArgumentParser(); add_work_arg(ap); a = ap.parse_args(); W = Paths(a.work)
    os.makedirs(W.root, exist_ok=True)
    out = {}
    for g in E.GAMES:
        r = P.evaluate(g, P.random_policy, C.BASELINE_EPISODES, seed=C.BASELINE_SEED)
        h = P.evaluate(g, P.heuristic_policy(g), C.BASELINE_EPISODES, seed=C.BASELINE_SEED)
        out[g] = dict(random=r, heuristic=h, frac=C.ACCEPT_FRAC, threshold=round(r["mean"] + C.ACCEPT_FRAC * (h["mean"] - r["mean"]), 3))
        print(g, "random %.2f  scripted %.2f  threshold %.2f" % (r["mean"], h["mean"], out[g]["threshold"]))
    json.dump(out, open(W.thresholds, "w"), indent=2)


if __name__ == "__main__":
    main()
