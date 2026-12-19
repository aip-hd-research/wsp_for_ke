"""Four vectorised 10x10 grid games. Obs (B, 500), idx = c*100 + row*10 + col; channels: agent, moving objects, targets, obstacles, moving at t-1.
Actions: 0 no-op, 1 up, 2 down, 3 left, 4 right. Envs auto-reset; info["ep_return"] is NaN where no episode finished."""
from collections import deque

import numpy as np

H = W = 10
N_CH = 5
OBS_DIM = N_CH * H * W
N_ACTIONS = 5
NOOP, UP, DOWN, LEFT, RIGHT = range(5)
DR = np.array([0, -1, 1, 0, 0])
DC = np.array([0, 0, 0, -1, 1])
MAX_STEPS = 200


class GridEnv:
    name = "base"

    def __init__(self, n_envs, seed=0):
        self.B = n_envs
        self.rng = np.random.default_rng(seed)
        self.t = np.zeros(n_envs, dtype=np.int64)
        self.ret = np.zeros(n_envs, dtype=np.float64)
        self.prev_moving = np.zeros((n_envs, H, W), dtype=np.float32)

    def _reset_idx(self, idx):
        raise NotImplementedError

    def _step(self, a):
        """Return reward and terminal flag (both shape B)."""
        raise NotImplementedError

    def _channels(self):
        """(B, 4, H, W) for channels 0..3."""
        raise NotImplementedError

    def reset(self):
        idx = np.arange(self.B)
        self._reset_idx(idx)
        self.t[:] = 0
        self.ret[:] = 0
        ch = self._channels()
        self.prev_moving[:] = ch[:, 1]  # at t=0 the previous frame equals the current one
        return self._obs(ch)

    def _obs(self, ch):
        full = np.concatenate([ch, self.prev_moving[:, None]], axis=1)
        return full.reshape(self.B, OBS_DIM).astype(np.float32)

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
        if done.any():
            idx = np.nonzero(done)[0]
            info["ep_return"][idx] = self.ret[idx]
            info["ep_len"][idx] = self.t[idx]
            self._reset_idx(idx)
            self.t[idx] = 0
            self.ret[idx] = 0
            self.prev_moving[idx] = self._channels()[idx, 1]
        return self._obs(self._channels()), r.astype(np.float32), done, info


class Breakout(GridEnv):
    """Paddle (width 3), diagonal ball, bricks in rows 1-2: +1 per brick; the ball passing the paddle row ends the episode."""
    name = "breakout"
    PW = 3
    BRICK_ROWS = (1, 2)

    def __init__(self, n_envs, seed=0):
        super().__init__(n_envs, seed)
        B = n_envs
        self.px = np.zeros(B, np.int64)
        self.br = np.zeros(B, np.int64); self.bc = np.zeros(B, np.int64)
        self.vr = np.zeros(B, np.int64); self.vc = np.zeros(B, np.int64)
        self.bricks = np.zeros((B, H, W), bool)

    def _reset_idx(self, idx):
        n = len(idx)
        self.px[idx] = self.rng.integers(0, W - self.PW + 1, n)
        self.br[idx] = self.rng.integers(4, 7, n)
        self.bc[idx] = self.rng.integers(0, W, n)
        self.vr[idx] = 1
        self.vc[idx] = self.rng.choice([-1, 1], n)
        self.bricks[idx] = False
        for r in self.BRICK_ROWS:
            self.bricks[idx, r, :] = True

    def _step(self, a):
        B = self.B; ar = np.arange(B)
        rew = np.zeros(B); term = np.zeros(B, bool)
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
            off = nc[i] - self.px[i]  # 0 left, 1 mid, 2 right
            self.vc[i] = np.where(off == 0, -1, np.where(off == 2, 1, self.vc[i]))
        miss = at_pad & ~on
        term |= miss
        move = ~brick & ~on
        self.br[move] = nr[move]; self.bc[move] = nc[move]
        empty = ~self.bricks.reshape(B, -1).any(1)
        if empty.any():
            for r in self.BRICK_ROWS:
                self.bricks[empty, r, :] = True
        return rew, term

    def _channels(self):
        B = self.B; ar = np.arange(B)
        ch = np.zeros((B, 4, H, W), np.float32)
        for k in range(self.PW):
            ch[ar, 0, H - 1, self.px + k] = 1
        ok = (self.br >= 0) & (self.br < H)
        ch[ar[ok], 1, self.br[ok], self.bc[ok]] = 1
        ch[:, 2] = self.bricks
        return ch


class Pong(GridEnv):
    """Agent paddle right, imperfect scripted opponent left: +1 when the ball passes the opponent, -1 when it passes the agent; fixed 200 steps."""
    name = "pong"
    PH = 3
    OPP_P = 0.6

    def __init__(self, n_envs, seed=0):
        super().__init__(n_envs, seed)
        B = n_envs
        self.py = np.zeros(B, np.int64); self.oy = np.zeros(B, np.int64)
        self.br = np.zeros(B, np.int64); self.bc = np.zeros(B, np.int64)
        self.vr = np.zeros(B, np.int64); self.vc = np.zeros(B, np.int64)

    def _serve(self, idx):
        n = len(idx)
        self.br[idx] = self.rng.integers(2, 8, n)
        self.bc[idx] = self.rng.integers(4, 6, n)
        self.vr[idx] = self.rng.choice([-1, 1], n)
        self.vc[idx] = self.rng.choice([-1, 1], n)

    def _reset_idx(self, idx):
        self.py[idx] = self.rng.integers(0, H - self.PH + 1, len(idx))
        self.oy[idx] = self.rng.integers(0, H - self.PH + 1, len(idx))
        self._serve(idx)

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
        rew[lost] -= 1.0
        rew[won] += 1.0
        sc = np.nonzero(lost | won)[0]
        if len(sc):
            self._serve(sc)
        return rew, term

    def _channels(self):
        B = self.B; ar = np.arange(B)
        ch = np.zeros((B, 4, H, W), np.float32)
        for k in range(self.PH):
            ch[ar, 0, self.py + k, W - 1] = 1
            ch[ar, 1, self.oy + k, 0] = 1
        ch[ar, 1, self.br, self.bc] = 1
        return ch


PACMAN_MAZE = [
    "##########",
    "#........#",
    "#.##..##.#",
    "#.#....#.#",
    "#...##...#",
    "#...##...#",
    "#.#....#.#",
    "#.##..##.#",
    "#........#",
    "##########",
]


class PacMan(GridEnv):
    """Maze with pellets (+1, refill when all eaten) and two ghosts (move with p 0.5, then chase with p 0.5); ghost contact -1 and ends the episode."""
    name = "pacman"
    N_GHOSTS = 2
    GHOST_MOVE_P = 0.5
    CHASE_P = 0.5
    START = (8, 4)
    GHOST_STARTS = ((1, 1), (1, 8))

    def __init__(self, n_envs, seed=0):
        super().__init__(n_envs, seed)
        B = n_envs
        self.walls = np.array([[c == "#" for c in row] for row in PACMAN_MAZE])
        self.free0 = ~self.walls
        self.ar_ = np.zeros(B, np.int64); self.ac = np.zeros(B, np.int64)
        self.gr = np.zeros((B, self.N_GHOSTS), np.int64); self.gc = np.zeros((B, self.N_GHOSTS), np.int64)
        self.pellets = np.zeros((B, H, W), bool)

    def _reset_idx(self, idx):
        self.ar_[idx], self.ac[idx] = self.START
        for g, (r, c) in enumerate(self.GHOST_STARTS):
            self.gr[idx, g] = r; self.gc[idx, g] = c
        self.pellets[idx] = self.free0
        self.pellets[idx, self.START[0], self.START[1]] = False

    def _collide(self):
        return ((self.gr == self.ar_[:, None]) & (self.gc == self.ac[:, None])).any(1)

    def _step(self, a):
        B = self.B; ar = np.arange(B)
        rew = np.zeros(B)
        old_r, old_c = self.ar_.copy(), self.ac.copy()
        nr = self.ar_ + DR[a]; nc = self.ac + DC[a]
        ok = ~self.walls[nr, nc]
        self.ar_ = np.where(ok, nr, self.ar_); self.ac = np.where(ok, nc, self.ac)
        term = self._collide()
        eat = self.pellets[ar, self.ar_, self.ac] & ~term
        self.pellets[ar[eat], self.ar_[eat], self.ac[eat]] = False
        rew[eat] += 1.0
        for g in range(self.N_GHOSTS):
            gr, gc = self.gr[:, g], self.gc[:, g]
            cand_r = gr[:, None] + DR[None, 1:]
            cand_c = gc[:, None] + DC[None, 1:]
            legal = ~self.walls[cand_r, cand_c]
            dist = np.abs(cand_r - self.ar_[:, None]) + np.abs(cand_c - self.ac[:, None])
            dist = np.where(legal, dist, 999)
            chase_choice = np.argmin(dist + self.rng.random((B, 4)) * 0.1, axis=1)
            rnd = np.where(legal, self.rng.random((B, 4)), -1.0)
            rand_choice = np.argmax(rnd, axis=1)
            choice = np.where(self.rng.random(B) < self.CHASE_P, chase_choice, rand_choice)
            move = self.rng.random(B) < self.GHOST_MOVE_P
            ngr = cand_r[ar, choice]; ngc = cand_c[ar, choice]
            # swap: ghost and agent exchange cells
            swap = move & (ngr == old_r) & (ngc == old_c) & (gr == self.ar_) & (gc == self.ac)
            term |= swap
            self.gr[:, g] = np.where(move, ngr, gr)
            self.gc[:, g] = np.where(move, ngc, gc)
        term |= self._collide()
        rew[term] -= 1.0
        empty = ~self.pellets.reshape(B, -1).any(1)
        if empty.any():
            self.pellets[empty] = self.free0
            self.pellets[ar[empty], self.ar_[empty], self.ac[empty]] = False
        return rew, term

    def _channels(self):
        B = self.B; ar = np.arange(B)
        ch = np.zeros((B, 4, H, W), np.float32)
        ch[ar, 0, self.ar_, self.ac] = 1
        for g in range(self.N_GHOSTS):
            ch[ar, 1, self.gr[:, g], self.gc[:, g]] = 1
        ch[:, 2] = self.pellets
        ch[:, 3] = self.walls
        return ch


class Freeway(GridEnv):
    """Agent in col 4 crosses 8 car lanes: row 0 gives +1 and returns it to row 9; a car hit pushes it back 2 rows; fixed 200 steps."""
    name = "freeway"
    COL = 4
    LANES = np.arange(1, 9)
    LANE_DIR = np.array([1, -1, 1, -1, 1, -1, 1, -1])
    LANE_PERIOD = np.array([1, 2, 1, 2, 2, 1, 2, 1])  # move every k steps
    CARS_PER_LANE = 2
    HIT_PUSHBACK = 2

    def __init__(self, n_envs, seed=0):
        super().__init__(n_envs, seed)
        B = n_envs
        self.ay = np.zeros(B, np.int64)
        self.cx = np.zeros((B, 8, self.CARS_PER_LANE), np.int64)
        self.phase = np.zeros((B, 8), np.int64)

    def _reset_idx(self, idx):
        n = len(idx)
        self.ay[idx] = H - 1
        first = self.rng.integers(0, W, (n, 8))
        self.cx[idx, :, 0] = first
        self.cx[idx, :, 1] = (first + 5) % W
        self.phase[idx] = self.rng.integers(0, 2, (n, 8))

    def _car_at_agent(self):
        lane = self.ay - 1
        inl = (lane >= 0) & (lane < 8)
        hit = np.zeros(self.B, bool)
        i = np.nonzero(inl)[0]
        hit[i] = (self.cx[i, lane[i]] == self.COL).any(1)
        return hit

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
        goal = self.ay == 0
        rew[goal] += 1.0
        self.ay[goal] = H - 1
        return rew, term

    def _channels(self):
        B = self.B; ar = np.arange(B)
        ch = np.zeros((B, 4, H, W), np.float32)
        ch[ar, 0, self.ay, self.COL] = 1
        for k in range(self.CARS_PER_LANE):
            for l in range(8):
                ch[ar, 1, self.LANES[l], self.cx[:, l, k]] = 1
        ch[:, 2, 0, :] = 1
        return ch


GAMES = {"breakout": Breakout, "pong": Pong, "pacman": PacMan, "freeway": Freeway}

_PAC_D = None


def pac_dist():
    """All-pairs maze distance (BFS) between the 100 cells; 999 for walls."""
    global _PAC_D
    if _PAC_D is None:
        walls = np.array([[c == "#" for c in r] for r in PACMAN_MAZE])
        D = np.full((100, 100), 999, np.int64)
        for s in range(100):
            if walls.flat[s]:
                continue
            D[s, s] = 0
            q = deque([s])
            while q:
                u = q.popleft(); r, c = divmod(u, 10)
                for a in range(1, 5):
                    nr, nc = r + DR[a], c + DC[a]
                    v = nr * 10 + nc
                    if not walls[nr, nc] and D[s, v] == 999:
                        D[s, v] = D[s, u] + 1; q.append(v)
        _PAC_D = D
    return _PAC_D
