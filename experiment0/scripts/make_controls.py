"""Permutation control: one control network per selected twin, redrawn until its return is at chance.
Usage: python scripts/make_controls.py --work <WORK>"""
import argparse, hashlib, json, os

import numpy as np

import _setup  # noqa: F401
from wsr import config as C, export as X, mlp, policies as P
from wsr.ppo import ckpt_name
from wsr.paths import Paths, add_work_arg


def ret(game, txt):
    return P.evaluate(game, P.mlp_policy(X.from_text(txt), "sample"), C.CTRL_EPISODES, seed=C.CTRL_EVAL_SEED)


def sha(txt):
    return hashlib.sha256(txt.encode()).hexdigest()


def build_control(p, p0, game, seed, attempt):
    rng_seed = C.CTRL_SEED + 1000 * seed + 100 * C.CTRL_GAME_ORDER.index(game) + attempt
    q, frac = X.permute_trained(p, p0, np.random.default_rng(rng_seed), C.MOVED_TOL)
    return X.to_text(q, C.EXPORT_DECIMALS), frac, rng_seed


def main():
    ap = argparse.ArgumentParser(); add_work_arg(ap)
    ap.add_argument("--n-ckpt", type=int, default=C.N_CKPT)
    a = ap.parse_args(); W = Paths(a.work)
    sel = json.load(open(os.path.join(W.selection, "selection.json")))
    rand = {g: P.evaluate(g, P.random_policy, C.CTRL_EPISODES, seed=C.CTRL_EVAL_SEED) for g in C.CTRL_GAME_ORDER}
    rows = []
    for v, xs in sorted(sel.items()):
        for x in xs:
            g, s, k = x["game"], x["seed"], x["stop_k"]
            d = W.run_dir(g, s)
            p, p0 = mlp.load(os.path.join(d, ckpt_name(k, a.n_ckpt))), mlp.load(os.path.join(d, ckpt_name(0, a.n_ckpt)))
            twin_txt = X.to_text(p, C.EXPORT_DECIMALS); r_twin = ret(g, twin_txt)
            limit = rand[g]["mean"] + C.CTRL_CHANCE_MARGIN * (r_twin["mean"] - rand[g]["mean"])
            tries = []
            for attempt in range(C.CTRL_MAX_TRIES):
                txt, frac, rng_seed = build_control(p, p0, g, s, attempt)
                r_ctrl = ret(g, txt)
                tries.append(dict(attempt=attempt, rng_seed=rng_seed, ret=r_ctrl, chance_limit=limit, at_chance=r_ctrl["mean"] <= limit))
                if r_ctrl["mean"] <= limit:
                    break
            nd = os.path.join(W.control, "networks", f"{g}_s{s}"); os.makedirs(nd, exist_ok=True)
            open(os.path.join(nd, "twin.txt"), "w").write(twin_txt)
            open(os.path.join(nd, "control.txt"), "w").write(txt)
            counts = {t: dict(total=int(p[t].size), trained=int((np.abs(p[t] - p0[t]) > C.MOVED_TOL).sum())) for t in mlp.KEYS}
            rows.append(dict(game=g, seed=s, variant=v, rank=x["rank"], stop_k=k, sha256_control=sha(txt), sha256_twin=sha(twin_txt),
                             ret_twin=r_twin, ret_random=rand[g], tries=tries, at_chance=tries[-1]["at_chance"],
                             rng_seed=tries[-1]["rng_seed"], counts=counts, frac=frac))
            print(f"{g} s{s}: twin {r_twin['mean']:.2f} control {tries[-1]['ret']['mean']:.2f} random {rand[g]['mean']:.2f} "
                  f"tries {len(tries)} trained {sum(c['trained'] for c in counts.values())}/{sum(c['total'] for c in counts.values())}", flush=True)
    os.makedirs(W.control, exist_ok=True)
    json.dump(dict(params=dict(ctrl_seed=C.CTRL_SEED, moved_tol=C.MOVED_TOL, episodes=C.CTRL_EPISODES, eval_seed=C.CTRL_EVAL_SEED),
                   controls=rows), open(os.path.join(W.control, "controls.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
