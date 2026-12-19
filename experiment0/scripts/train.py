"""PPO training of every base twin and its variant (same seed, same initial weights).
Usage: python scripts/train.py --work <WORK> [--procs 40]"""
import argparse, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

import _setup  # noqa: F401
from wsr import config as C
from wsr.paths import Paths, add_work_arg

HERE = os.path.dirname(os.path.abspath(__file__))


def train_one(work, name, seed, total_steps, n_ckpt):
    from wsr import ppo
    cfg = dict(C.PPO, total_steps=total_steps)
    out = Paths(work).run_dir(name, seed)
    _, steps, secs = ppo.train(name, seed, cfg, out, n_ckpt=n_ckpt)
    json.dump(dict(name=name, seed=seed, steps=steps, wallclock_s=secs, n_ckpt=n_ckpt, config=cfg),
              open(os.path.join(out, "result.json"), "w"), indent=2)


def jobs():
    J = []
    for rank in range(5):
        for game in C.BASE_GAMES:
            s = C.SEEDS[game][rank]
            J += [(game, s), (C.VARIANT_OF[game], s)]
    return J


def main():
    ap = argparse.ArgumentParser(); add_work_arg(ap)
    ap.add_argument("--procs", type=int, default=40)
    ap.add_argument("--only", default="", help="comma-separated name:seed list")
    ap.add_argument("--total-steps", type=int, default=C.PPO["total_steps"])
    ap.add_argument("--n-ckpt", type=int, default=C.N_CKPT)
    a = ap.parse_args(); W = Paths(a.work)
    J = [(x.split(":")[0], int(x.split(":")[1])) for x in a.only.split(",")] if a.only else jobs()

    def run(job):
        name, s = job; d = W.run_dir(name, s)
        if os.path.exists(os.path.join(d, "result.json")):
            return
        os.makedirs(d, exist_ok=True)
        env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
        code = (f"import sys; sys.path.insert(0, {HERE!r}); import train as T; "
                f"T.train_one({W.root!r}, {name!r}, {s}, {a.total_steps}, {a.n_ckpt})")
        with open(os.path.join(d, "stdout.log"), "w") as f:
            subprocess.run([sys.executable, "-c", code], stdout=f, stderr=subprocess.STDOUT, env=env, check=False)

    with ThreadPoolExecutor(a.procs) as ex:
        list(ex.map(run, J))


if __name__ == "__main__":
    main()
