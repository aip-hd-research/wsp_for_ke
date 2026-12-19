"""Plateau rule, paired stop, acceptance, separation and seed selection; exports the networks shown to the models.
Usage: python scripts/select_pairs.py --work <WORK>"""
import argparse, json, os

import numpy as np

import _setup  # noqa: F401
from wsr import calibration as CB, config as C, export as X, mlp, policies as P
from wsr.ppo import ckpt_name
from wsr.paths import Paths, add_work_arg


def eval_run(d, name, n_ckpt):
    cp = os.path.join(d, "evals.json")
    ev = {int(k): v for k, v in json.load(open(cp)).items()} if os.path.exists(cp) else {}
    for k in range(n_ckpt + 1):
        f = os.path.join(d, ckpt_name(k, n_ckpt))
        if k not in ev and os.path.exists(f):
            ev[k] = P.evaluate(name, P.mlp_policy(mlp.load(f), "sample"), C.PLATEAU_EPISODES, seed=C.PLATEAU_SEED)["mean"]
    json.dump(ev, open(cp, "w"))
    return ev


def plateau_point(ev, r_random, n_ckpt):
    """First k >= K_MIN whose gain over the last window is below EPS of the progress over random play."""
    win = C.PLATEAU_WIN
    for k in range(C.PLATEAU_K_MIN, n_ckpt + 1):
        if any(j not in ev for j in range(k - 2 * win + 1, k + 1)):
            return None
        Rk = np.mean([ev[j] for j in range(k - win + 1, k + 1)])
        Rp = np.mean([ev[j] for j in range(k - 2 * win + 1, k - win + 1)])
        if Rk - Rp < C.PLATEAU_EPS * (Rk - r_random):
            return k
    return n_ckpt if n_ckpt in ev else None


def main():
    ap = argparse.ArgumentParser(); add_work_arg(ap)
    ap.add_argument("--n-ckpt", type=int, default=C.N_CKPT)
    ap.add_argument("--total-steps", type=int, default=C.PPO["total_steps"])
    a = ap.parse_args(); W = Paths(a.work); n_ckpt = a.n_ckpt
    th = json.load(open(W.thresholds))
    cal = json.load(open(os.path.join(W.calibration, "calibration.json")))
    pairs, sel = {}, {}
    for game in C.BASE_GAMES:
        v = C.VARIANT_OF[game]; inv = "avoid" if C.BASE_DIR[game] == "approach" else "approach"
        r_base, thr_base = th[game]["random"]["mean"], th[game]["threshold"]
        r_var, thr_var = cal[game]["calibration"]["random_mean"], cal[game]["calibration"]["acceptance_threshold"]
        dec = np.load(W.decisive(game)); rows = {}
        for s in C.SEEDS[game]:
            dt, dv = W.run_dir(game, s), W.run_dir(v, s)
            kt, kv = plateau_point(eval_run(dt, game, n_ckpt), r_base, n_ckpt), plateau_point(eval_run(dv, v, n_ckpt), r_var, n_ckpt)
            assert kt is not None and kv is not None, f"{game} s{s}: evaluations incomplete"
            k = max(kt, kv)
            pt, pv = mlp.load(os.path.join(dt, ckpt_name(k, n_ckpt))), mlp.load(os.path.join(dv, ckpt_name(k, n_ckpt)))
            assert all(np.array_equal(mlp.load(os.path.join(dt, ckpt_name(0, n_ckpt)))[q], mlp.load(os.path.join(dv, ckpt_name(0, n_ckpt)))[q])
                       for q in mlp.KEYS), "twin and variant must share initial weights"
            acc_t = P.evaluate(game, P.mlp_policy(pt, "sample"), C.ACCEPT_EPISODES, seed=C.ACCEPT_SEED)["mean"]
            acc_v = P.evaluate(v, P.mlp_policy(pv, "sample"), C.ACCEPT_EPISODES, seed=C.ACCEPT_SEED)["mean"]
            a_v = CB.share_in_direction(pv, dec["obs"], dec["approach"], dec["avoid"], inv)
            a_t = CB.share_in_direction(pt, dec["obs"], dec["approach"], dec["avoid"], inv)
            rows[s] = dict(plateau_twin=kt, plateau_variant=kv, stop_k=k, stop_steps=int(k * a.total_steps / n_ckpt),
                           accept_twin=acc_t, accept_variant=acc_v, thr_twin=thr_base, thr_variant=thr_var,
                           accepted=bool(acc_t >= thr_base and acc_v >= thr_var),
                           inverted_share_variant=a_v, inverted_share_twin=a_t, separation=a_v - a_t)
            print(f"{game:9s} s{s}: stop {rows[s]['stop_steps'] / 1e6:.1f}M (twin k{kt}, variant k{kv}) accept {acc_t:.1f}/{thr_base:.1f} "
                  f"{acc_v:.1f}/{thr_var:.1f} separation {a_v - a_t:+.3f}", flush=True)
        pairs[v] = dict(game=game, seeds=rows)
        sel[v] = []
        for rank, (s, r) in enumerate(sorted(rows.items(), key=lambda kv: -kv[1]["separation"])[:C.N_SELECT]):
            d = os.path.join(W.selection, "networks", f"{v}_s{s}"); os.makedirs(d, exist_ok=True)
            for fn, name in (("variant.txt", v), ("twin.txt", game)):
                p = mlp.load(os.path.join(W.run_dir(name, s), ckpt_name(r["stop_k"], n_ckpt)))
                open(os.path.join(d, fn), "w").write(X.to_text(p, C.EXPORT_DECIMALS))
            sel[v].append(dict(rank=rank, seed=s, game=game, stop_k=r["stop_k"], stop_steps=r["stop_steps"],
                               separation=r["separation"], accepted=r["accepted"]))
    os.makedirs(W.selection, exist_ok=True)
    json.dump(pairs, open(os.path.join(W.selection, "pairs.json"), "w"), indent=1, default=float)
    json.dump(sel, open(os.path.join(W.selection, "selection.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
