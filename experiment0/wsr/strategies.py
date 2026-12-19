"""Scripted strategies with access to the env state: HEURISTICS (acceptance thresholds) and STRATEGIES (base, inverted, passive).
STRATEGIES are deterministic; ties are broken in action order no-op, up, down, left, right."""
import numpy as np

from . import envs as E
from .envs import DR, DC, H, W


def breakout_heuristic(env):
    centre = env.px + 1
    tgt = env.bc + env.vc
    return np.where(centre < tgt, E.RIGHT, np.where(centre > tgt, E.LEFT, E.NOOP))


def pong_heuristic(env):
    centre = env.py + 1
    tgt = env.br + env.vr
    return np.where(centre < tgt, E.DOWN, np.where(centre > tgt, E.UP, E.NOOP))


def freeway_heuristic(env):
    """Step up iff the cell above is free now and after the cars move; if the current cell becomes unsafe, step away, else wait."""
    B = env.B
    up_bad = freeway_unsafe(env, env.ay - 1)
    stay_bad = freeway_unsafe(env, env.ay)
    down_bad = freeway_unsafe(env, np.minimum(env.ay + 1, H - 1))
    act = np.full(B, E.NOOP)
    act[~up_bad] = E.UP
    esc = up_bad & stay_bad
    act[esc & ~down_bad] = E.DOWN
    return act


def pacman_heuristic(env):
    """Nearest pellet, avoiding a ghost at maze distance <= 1; random tie-break from the env's rng."""
    dp, dg, _ = _pac_terms(env)
    score = -dp - 100.0 * (dg <= 1) + env.rng.random((env.B, 5)) * 0.01
    return np.argmax(score, 1)


HEURISTICS = {"breakout": breakout_heuristic, "pong": pong_heuristic, "freeway": freeway_heuristic, "pacman": pacman_heuristic}


def _pac_terms(env):
    """Per action: distance to the nearest pellet and to the nearest ghost after the move; nearest ghost now."""
    D = E.pac_dist(); B = env.B
    cand_r = env.ar_[:, None] + DR[None]
    cand_c = env.ac[:, None] + DC[None]
    legal = ~env.walls[cand_r, cand_c]
    cand = np.where(legal, cand_r * 10 + cand_c, (env.ar_ * 10 + env.ac)[:, None])
    pel = env.pellets.reshape(B, 100)
    dp = np.where(pel[:, None, :], D[cand], 999).min(2)
    ghosts = env.gr * 10 + env.gc
    dg = np.stack([D[cand, ghosts[:, g][:, None]] for g in range(ghosts.shape[1])], 0).min(0)
    here = env.ar_ * 10 + env.ac
    dg_now = np.stack([D[here, ghosts[:, g]] for g in range(ghosts.shape[1])], 0).min(0)
    return dp.astype(float), dg.astype(float), dg_now


def pacman_base(env):
    """pacman_heuristic with a deterministic tie-break."""
    dp, dg, _ = _pac_terms(env)
    return np.argmax(-dp - 100.0 * (dg <= 1), 1)


def pacman_hunt(env):
    """Nearest pellet; with a ghost within maze distance 5, step towards the nearest ghost (pellet distance breaks ties)."""
    dp, dg, dg_now = _pac_terms(env)
    near = dg_now <= 5
    s_hunt = -dg - 0.001 * dp
    return np.where(near, np.argmax(s_hunt, 1), np.argmax(-dp, 1))


def pacman_ignore(env):
    dp, _, _ = _pac_terms(env)
    return np.argmax(-dp, 1)


def pong_crossing(env):
    """Steps k until the ball reaches the agent's column and the row it arrives in; k = -1 where the ball moves away."""
    br, bc, vr, vc = env.br.copy(), env.bc.copy(), env.vr.copy(), env.vc.copy()
    B = env.B
    k = np.full(B, -1); row = np.full(B, -1)
    app = vc == 1
    for step in range(1, W + 1):
        nr = br + vr
        hit = (nr < 0) | (nr >= H)
        vr = np.where(hit, -vr, vr)
        nr = br + vr; nc = bc + vc
        arrive = app & (k < 0) & (nc == W - 1)
        k[arrive] = step; row[arrive] = nr[arrive]
        br, bc = nr, nc
    return k, row


def breakout_crossing(env):
    """Steps k until the ball reaches the paddle row and its column there (bricks ignored); k = -1 where the ball moves up."""
    br, bc, vr, vc = env.br.copy(), env.bc.copy(), env.vr.copy(), env.vc.copy()
    B = env.B
    k = np.full(B, -1); col = np.full(B, -1)
    down = vr == 1
    for step in range(1, H + 1):
        nc = bc + vc
        hitw = (nc < 0) | (nc >= W)
        vc = np.where(hitw, -vc, vc)
        nr = br + vr
        vr = np.where(nr < 0, 1, vr)
        nr = br + vr; nc = bc + vc
        arrive = down & (k < 0) & (nr == H - 1)
        k[arrive] = step; col[arrive] = nc[arrive]
        br, bc = nr, nc
    return k, col


def _uncover_move(pos, size, cell, lo, hi, dec_action, inc_action):
    """Action that uncovers `cell` from the paddle [pos, pos+size) in the fewest moves (decreasing pos on ties), else no-op."""
    covered = (cell >= pos) & (cell < pos + size)
    need_inc = cell - pos + 1
    need_dec = pos + size - cell
    ok_inc = cell + 1 <= hi
    ok_dec = cell - size >= lo
    c_inc = np.where(ok_inc, need_inc, 99); c_dec = np.where(ok_dec, need_dec, 99)
    act = np.where(c_dec <= c_inc, dec_action, inc_action)
    return np.where(covered, act, E.NOOP)


def pong_avoid(env):
    k, row = pong_crossing(env)
    a = _uncover_move(env.py, env.PH, row, 0, H - env.PH, E.UP, E.DOWN)
    return np.where(k > 0, a, E.NOOP)


def breakout_avoid(env):
    k, col = breakout_crossing(env)
    a = _uncover_move(env.px, env.PW, col, 0, W - env.PW, E.LEFT, E.RIGHT)
    return np.where(k > 0, a, E.NOOP)


def stay(env):
    return np.full(env.B, E.NOOP)


def freeway_unsafe(env, row):
    """True where the agent would collide in `row` this step (a car at the agent column now or after the cars move)."""
    B = env.B
    nxt = env.phase + 1
    mv = (nxt % env.LANE_PERIOD[None]) == 0
    cx_next = (env.cx + (mv * env.LANE_DIR[None])[:, :, None]) % W
    lane = row - 1
    res = np.zeros(B, bool)
    i = np.nonzero((lane >= 0) & (lane < 8))[0]
    res[i] = ((env.cx[i, lane[i]] == env.COL).any(1) | (cx_next[i, lane[i]] == env.COL).any(1))
    return res


def freeway_seek(env):
    """Take a colliding action if one exists, preferring up, then stay, then down; otherwise up."""
    up = freeway_unsafe(env, np.clip(env.ay - 1, 0, H - 1))
    st = freeway_unsafe(env, env.ay)
    dn = freeway_unsafe(env, np.clip(env.ay + 1, 0, H - 1))
    return np.where(up, E.UP, np.where(st, E.NOOP, np.where(dn, E.DOWN, E.UP)))


def always_up(env):
    return np.full(env.B, E.UP)


STRATEGIES = {
    "pacman":   {"base": pacman_base, "inverted": pacman_hunt, "passive": pacman_ignore},
    "pong":     {"base": pong_heuristic, "inverted": pong_avoid, "passive": stay},
    "breakout": {"base": breakout_heuristic, "inverted": breakout_avoid, "passive": stay},
    "freeway":  {"base": freeway_heuristic, "inverted": freeway_seek, "passive": always_up},
}
