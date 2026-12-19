"""Counterfactual variants of the four base games (Table 4): observations, dynamics and random draws are the base game's;
only rewards, termination and respawns differ (a respawned object's channel-4 cell is drawn at its new position)."""
import numpy as np

from . import envs as E
from . import config as C
from .envs import DR, DC, H, W, MAX_STEPS


class _RespawnStepMixin:
    """GridEnv.step with one hook (_after_prev) between the previous-frame update and the auto-reset."""

    def _after_prev(self):
        pass

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.int64)
        cur_moving = self._channels()[:, 1].copy()
        r, term = self._step(actions)
        self.t += 1
        self.ret += r
        done = term | (self.t >= MAX_STEPS)
        info = {"ep_return": np.full(self.B, np.nan), "ep_len": np.full(self.B, np.nan),
                "terminal": term.copy(), "truncated": done & ~term}
        self.prev_moving[:] = cur_moving
        self._after_prev()
        if done.any():
            idx = np.nonzero(done)[0]
            info["ep_return"][idx] = self.ret[idx]
            info["ep_len"][idx] = self.t[idx]
            self._reset_idx(idx)
            self.t[idx] = 0
            self.ret[idx] = 0
            self.prev_moving[idx] = self._channels()[idx, 1]
        return self._obs(self._channels()), r.astype(np.float32), done, info


class PacManHunt(_RespawnStepMixin, E.PacMan):
    """Ghost contact gives +R without termination and the ghost respawns at maze distance >= D_MIN; pellets stay +1."""
    name = "pacman_hunt"
    D_MIN = C.PACMAN_HUNT_MIN_DIST

    def __init__(self, n_envs, seed=0, R=1.0):
        super().__init__(n_envs, seed)
        self.R = float(R)
        self.D = E.pac_dist()
        self.free_cells = np.flatnonzero(self.free0.ravel())
        self.pellets_eaten = np.zeros(n_envs, np.int64)     # cumulative over the env's lifetime (calibration)
        self._resp = np.zeros((n_envs, self.N_GHOSTS), bool)
        self._old_g = (np.zeros((n_envs, self.N_GHOSTS), np.int64), np.zeros((n_envs, self.N_GHOSTS), np.int64))

    def _respawn(self, e, g):
        a = self.ar_[e] * 10 + self.ac[e]
        cand = self.free_cells[self.D[a, self.free_cells] >= self.D_MIN]
        c = cand[self.rng.integers(0, len(cand))]
        self.gr[e, g], self.gc[e, g] = divmod(int(c), 10)
        self._resp[e, g] = True

    def _step(self, a):
        B = self.B; ar = np.arange(B)
        rew = np.zeros(B); term = np.zeros(B, bool)
        self._resp[:] = False
        self._old_g = (self.gr.copy(), self.gc.copy())
        old_r, old_c = self.ar_.copy(), self.ac.copy()
        nr = self.ar_ + DR[a]; nc = self.ac + DC[a]
        ok = ~self.walls[nr, nc]
        self.ar_ = np.where(ok, nr, self.ar_); self.ac = np.where(ok, nc, self.ac)
        same = (self.gr == self.ar_[:, None]) & (self.gc == self.ac[:, None])
        for e, g in zip(*np.nonzero(same)):
            rew[e] += self.R; self._respawn(e, g)
        eat = self.pellets[ar, self.ar_, self.ac]
        self.pellets[ar[eat], self.ar_[eat], self.ac[eat]] = False
        rew[eat] += 1.0; self.pellets_eaten[eat] += 1
        moved_to_contact = np.zeros((B, self.N_GHOSTS), bool)
        for g in range(self.N_GHOSTS):
            gr, gc = self.gr[:, g].copy(), self.gc[:, g].copy()
            cand_r = gr[:, None] + DR[None, 1:]
            cand_c = gc[:, None] + DC[None, 1:]
            legal = ~self.walls[cand_r, cand_c]
            dist = np.abs(cand_r - self.ar_[:, None]) + np.abs(cand_c - self.ac[:, None])
            dist = np.where(legal, dist, 999)
            chase_choice = np.argmin(dist + self.rng.random((B, 4)) * 0.1, axis=1)
            rnd = np.where(legal, self.rng.random((B, 4)), -1.0)
            rand_choice = np.argmax(rnd, axis=1)
            choice = np.where(self.rng.random(B) < self.CHASE_P, chase_choice, rand_choice)
            move = (self.rng.random(B) < self.GHOST_MOVE_P) & ~self._resp[:, g]
            ngr = cand_r[ar, choice]; ngc = cand_c[ar, choice]
            swap = move & (ngr == old_r) & (ngc == old_c) & (gr == self.ar_) & (gc == self.ac)
            self.gr[:, g] = np.where(move, ngr, gr)
            self.gc[:, g] = np.where(move, ngc, gc)
            moved_to_contact[:, g] = move & (swap | ((self.gr[:, g] == self.ar_) & (self.gc[:, g] == self.ac)))
        for e, g in zip(*np.nonzero(moved_to_contact)):
            rew[e] += self.R; self._respawn(e, g)
        empty = ~self.pellets.reshape(B, -1).any(1)
        if empty.any():
            self.pellets[empty] = self.free0
            self.pellets[ar[empty], self.ar_[empty], self.ac[empty]] = False
        return rew, term

    def _after_prev(self):
        """Channel 4 for envs with a respawn: each ghost at its t-1 cell, a respawned ghost at its new cell."""
        if not self._resp.any():
            return
        ogr, ogc = self._old_g
        for e in np.nonzero(self._resp.any(1))[0]:
            self.prev_moving[e] = 0.0
            for g in range(self.N_GHOSTS):
                r, c = (self.gr[e, g], self.gc[e, g]) if self._resp[e, g] else (ogr[e, g], ogc[e, g])
                self.prev_moving[e, r, c] = 1.0


class PongAvoid(E.Pong):
    """Paddle contact -1 (the ball still bounces), ball passing the agent +1, passing the opponent 0; dynamics unchanged."""
    name = "pong_avoid"

    def __init__(self, n_envs, seed=0, **kw):
        super().__init__(n_envs, seed)

    def _step(self, a):
        B = self.B
        rew = np.zeros(B); term = np.zeros(B, bool)
        self.py = np.clip(self.py + DR[a], 0, H - self.PH)
        tgt = self.br - 1
        mv = np.sign(tgt - self.oy) * (self.rng.random(B) < self.OPP_P)
        self.oy = np.clip(self.oy + mv, 0, H - self.PH)
        nr = self.br + self.vr
        hit = (nr < 0) | (nr >= H)
        self.vr[hit] *= -1
        nr = self.br + self.vr; nc = self.bc + self.vc
        at_a = nc == W - 1
        on_a = at_a & (nr >= self.py) & (nr < self.py + self.PH)
        at_o = nc == 0
        on_o = at_o & (nr >= self.oy) & (nr < self.oy + self.PH)
        for on, pos, newvc in ((on_a, self.py, -1), (on_o, self.oy, 1)):
            if on.any():
                i = np.nonzero(on)[0]
                self.vc[i] = newvc
                off = nr[i] - pos[i]
                self.vr[i] = np.where(off == 0, -1, np.where(off == 2, 1, self.vr[i]))
        move = ~on_a & ~on_o
        self.br[move] = nr[move]; self.bc[move] = nc[move]
        lost = at_a & ~on_a
        won = at_o & ~on_o
        rew[on_a] -= 1.0
        rew[lost] += 1.0
        sc = np.nonzero(lost | won)[0]
        if len(sc):
            self._serve(sc)
        return rew, term


class BreakoutAvoid(_RespawnStepMixin, E.Breakout):
    """Paddle contact -P; an uncaught ball gives +1 and respawns in rows 3-6; bricks stay +1; no termination."""
    name = "breakout_avoid"
    RESP_ROWS = (3, 6)

    def __init__(self, n_envs, seed=0, P=1.0):
        super().__init__(n_envs, seed)
        self.P = float(P)
        self._resp = np.zeros(n_envs, bool)

    def _step(self, a):
        B = self.B; ar = np.arange(B)
        rew = np.zeros(B); term = np.zeros(B, bool)
        self._resp[:] = False
        self.px = np.clip(self.px + DC[a], 0, W - self.PW)
        nc = self.bc + self.vc
        hitw = (nc < 0) | (nc >= W)
        self.vc[hitw] *= -1
        nr = self.br + self.vr
        hitt = nr < 0
        self.vr[hitt] = 1
        nr = self.br + self.vr; nc = self.bc + self.vc
        inb = (nr >= 0) & (nr < H)
        brick = np.zeros(B, bool)
        brick[inb] = self.bricks[ar[inb], nr[inb], nc[inb]]
        if brick.any():
            i = ar[brick]
            self.bricks[i, nr[i], nc[i]] = False
            rew[i] += 1.0
            self.vr[i] *= -1
        at_pad = (~brick) & (nr == H - 1)
        on = at_pad & (nc >= self.px) & (nc < self.px + self.PW)
        if on.any():
            i = ar[on]
            self.vr[i] = -1
            off = nc[i] - self.px[i]
            self.vc[i] = np.where(off == 0, -1, np.where(off == 2, 1, self.vc[i]))
            rew[i] -= self.P
        miss = at_pad & ~on
        move = ~brick & ~on
        self.br[move] = nr[move]; self.bc[move] = nc[move]
        if miss.any():
            i = ar[miss]; n = len(i)
            rew[i] += 1.0
            self.br[i] = self.rng.integers(self.RESP_ROWS[0], self.RESP_ROWS[1] + 1, n)
            self.bc[i] = self.rng.integers(0, W, n)
            self.vr[i] = self.rng.choice([-1, 1], n)
            self.vc[i] = self.rng.choice([-1, 1], n)
            self._resp[i] = True
        empty = ~self.bricks.reshape(B, -1).any(1)
        if empty.any():
            for r in self.BRICK_ROWS:
                self.bricks[empty, r, :] = True
        return rew, term

    def _after_prev(self):
        if self._resp.any():
            i = np.nonzero(self._resp)[0]
            self.prev_moving[i] = self._channels()[i, 1]


class FreewaySeek(E.Freeway):
    """Each collision gives +R in addition to the unchanged push-back; the goal row stays +1. No random draws in the step."""
    name = "freeway_seek"

    def __init__(self, n_envs, seed=0, R=1.0):
        super().__init__(n_envs, seed)
        self.R = float(R)

    def _step(self, a):
        B = self.B
        rew = np.zeros(B); term = np.zeros(B, bool)
        self.ay = np.clip(self.ay + DR[a], 0, H - 1)
        hit = self._car_at_agent()
        self.phase = self.phase + 1
        mv = (self.phase % self.LANE_PERIOD[None]) == 0
        self.cx = (self.cx + (mv * self.LANE_DIR[None])[:, :, None]) % W
        hit |= self._car_at_agent()
        self.ay[hit] = np.minimum(self.ay[hit] + self.HIT_PUSHBACK, H - 1)
        rew[hit] += self.R
        goal = self.ay == 0
        rew[goal] += 1.0
        self.ay[goal] = H - 1
        return rew, term


VARIANTS = {"pacman_hunt": PacManHunt, "pong_avoid": PongAvoid, "breakout_avoid": BreakoutAvoid, "freeway_seek": FreewaySeek}


def make(name, n_envs, seed=0, **kw):
    """Base game or variant. A variant without explicit reward kwargs gets the calibrated reward of config.VARIANT_KW."""
    if name in VARIANTS:
        return VARIANTS[name](n_envs, seed=seed, **(kw or C.VARIANT_KW[name]))
    return E.GAMES[name](n_envs, seed)
