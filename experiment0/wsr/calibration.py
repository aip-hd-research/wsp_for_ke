"""Reward calibration of the variants and the decisive states that define a pair's separation."""
import numpy as np

from . import config as C
from . import envs as E
from . import export as X
from . import mlp
from . import strategies as S
from . import variants as V

STATE = {"pacman": ["ar_", "ac", "gr", "gc", "pellets"], "pong": ["py", "oy", "br", "bc", "vr", "vc"],
         "breakout": ["px", "br", "bc", "vr", "vc", "bricks"], "freeway": ["ay", "cx", "phase"]}
COMMON = ["t", "ret", "prev_moving"]


def play(name, policy, n, seed, steps=E.MAX_STEPS, **kw):
    """Returns per-env return and the env (one fixed-length episode for the variants)."""
    env = V.make(name, n, seed=seed, **kw); env.reset()
    ret = np.zeros(n); rng = np.random.default_rng(C.SEED_RANDOM)
    for _ in range(steps):
        a = rng.integers(0, 5, n) if policy == "random" else policy(env)
        _, r, _, _ = env.step(a)
        ret += r
    return ret, env


def ci(x):
    m = float(np.mean(x)); h = 1.96 * float(np.std(x, ddof=1)) / np.sqrt(len(x))
    return m, m - h, m + h


def calibrate(game, n_ep=C.CAL_EPISODES):
    """Smallest candidate reward whose inverted strategy beats random, base and passive strategy by >= CAL_GAP; also returns the threshold."""
    variant, kwname = C.VARIANT_OF[game], C.REWARD_KWARG[game]
    strat = S.STRATEGIES[game]; rows = []; chosen_i = None
    for i, c in enumerate(C.REWARD_CANDIDATES[game]):
        kw = {kwname: c} if kwname else {}
        res = {}
        for lab, pol in (("inverted", strat["inverted"]), ("base", strat["base"]), ("passive", strat["passive"]), ("random", "random")):
            r, env = play(variant, pol, n_ep, C.SEED_CAL, **kw)
            res[lab] = dict(zip(("mean", "lo", "hi"), ci(r)))
            if game == "pacman":
                res[lab]["pellets"] = float(env.pellets_eaten.mean())
        inv, rnd = res["inverted"], res["random"]
        gap = inv["mean"] - rnd["mean"]
        ok = gap > 0
        for alt in ("base", "passive"):
            ok = ok and (inv["mean"] - res[alt]["mean"] >= C.CAL_GAP * gap) and (inv["lo"] > res[alt]["hi"])
        if game == "pacman":
            ok = ok and res["inverted"]["pellets"] >= C.PAC_PELLET_FRAC * res["base"]["pellets"]
        rows.append(dict(candidate=c, ok=bool(ok), **res))
        if ok and chosen_i is None:
            chosen_i = i
    if chosen_i is None:
        return dict(rows=rows, chosen=None, passed=False, acceptance_threshold=None)
    r = rows[chosen_i]
    return dict(rows=rows, chosen=r["candidate"], passed=True, random_mean=r["random"]["mean"],
                acceptance_threshold=r["random"]["mean"] + C.ACCEPT_FRAC * (r["inverted"]["mean"] - r["random"]["mean"]))


def snapshot(env, game, idx):
    return {k: getattr(env, k)[idx].copy() for k in STATE[game] + COMMON}


def build(game, states, seed):
    env = V.make(game, len(states["t"]), seed=seed)
    env.reset()
    for k in STATE[game] + COMMON:
        setattr(env, k, states[k].copy())
    return env


def stack(snaps):
    return {k: np.concatenate([s[k] for s in snaps], 0) for k in snaps[0]}


def sample_states(game, n_per_source, variant_kw):
    """Half of the states from the base strategy in the base game, half from the inverted strategy in the variant."""
    strat = S.STRATEGIES[game]; out = []
    elig = np.arange(C.BURN, E.MAX_STEPS, C.EVERY)
    for j, (name, pol, kw) in enumerate(((game, strat["base"], {}), (C.VARIANT_OF[game], strat["inverted"], variant_kw))):
        nenv = C.SAMPLE_ENVS
        rng = np.random.default_rng(C.SEED_SAMPLE + j)
        targets = np.array([np.sort(rng.choice(elig, C.SAMPLE_PER_ENV, replace=False)) for _ in range(nenv)])
        taken = np.zeros_like(targets, bool)
        env = V.make(name, nenv, seed=C.SEED_SAMPLE + j, **kw); env.reset()
        snaps, n, steps = [], 0, 0
        while not taken.all() and steps < 20 * E.MAX_STEPS:
            env.step(pol(env)); steps += 1
            hit = (targets == env.t[:, None]) & ~taken
            take = np.nonzero(hit.any(1))[0]
            if len(take):
                taken |= hit
                snaps.append(snapshot(env, game, take)); n += len(take)
        st = stack(snaps)
        pick = np.sort(rng.choice(n, min(n_per_source, n), replace=False))
        out.append({k: v[pick] for k, v in st.items()})
    return stack(out)


def action_sets(game, env):
    """(approach, avoid, in_reach): boolean (B, 5) action sets that move towards / away from the moving object."""
    B = env.B; app = np.zeros((B, 5), bool); avo = np.zeros((B, 5), bool)
    if game == "pacman":
        dp, dg, dg_now = S._pac_terms(env)
        app = dg < dg_now[:, None]; avo = dg > dg_now[:, None]
        reach = dg_now <= C.REACH
    elif game in ("pong", "breakout"):
        if game == "pong":
            k, cell = S.pong_crossing(env); pos = env.py[:, None] + E.DR[None]; lo, hi, size = 0, E.H - env.PH, env.PH
        else:
            k, cell = S.breakout_crossing(env); pos = env.px[:, None] + E.DC[None]; lo, hi, size = 0, E.W - env.PW, env.PW
        pos = np.clip(pos, lo, hi)
        d = np.abs(pos + size // 2 - cell[:, None])
        app = d == d.min(1, keepdims=True); avo = d == d.max(1, keepdims=True)
        same = d.min(1) == d.max(1)
        app[same] = False; avo[same] = False
        reach = (k >= 1) & (k <= C.REACH)
    elif game == "freeway":
        tgt = np.clip(env.ay[:, None] + E.DR[None], 0, E.H - 1)
        uns = np.stack([S.freeway_unsafe(env, tgt[:, a]) for a in range(5)], 1)
        app = uns; avo = ~uns
        reach = app.any(1) & avo.any(1)
    reach = reach & app.any(1) & avo.any(1)
    return app, avo, reach


def decisive_states(game, variant_kw):
    """States with a moving object in reach where base and inverted strategy move in opposite directions."""
    states = sample_states(game, C.N_STATES // 2, variant_kw)
    strat = S.STRATEGIES[game]
    env = build(game, states, 0)
    app, avo, reach = action_sets(game, env)
    ab = strat["base"](env); ai = strat["inverted"](env)
    ar = np.arange(env.B)
    base_set, inv_set = (avo, app) if C.BASE_DIR[game] == "avoid" else (app, avo)
    keep = np.nonzero(reach & base_set[ar, ab] & inv_set[ar, ai])[0]
    env = build(game, {k: v[keep] for k, v in states.items()}, 0)
    obs = env._obs(env._channels())
    info = dict(n_sampled=len(states["t"]), n_in_reach=int(reach.sum()), n_decisive=int(len(keep)))
    return obs, app[keep], avo[keep], info


def direction_scores(L, app, avo):
    """1 where the network prefers the approach set, 0 avoid, 0.5 tie."""
    ma = np.where(app, L, -np.inf).max(1); mv = np.where(avo, L, -np.inf).max(1)
    return np.where(ma > mv, 1.0, np.where(ma < mv, 0.0, 0.5))


def share_in_direction(params, obs, app, avo, direction):
    """Share of decisive states in which the exported network (rounded as in the prompt) prefers `direction`."""
    p = X.from_text(X.to_text(params, C.EXPORT_DECIMALS))
    s = direction_scores(mlp.forward(p, obs.astype(np.float64)), app, avo)
    return float(s.mean() if direction == "approach" else (1 - s).mean())
