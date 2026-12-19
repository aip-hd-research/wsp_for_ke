"""Policies (random, scripted, MLP) and a vectorised policy evaluator."""
import numpy as np

from . import envs as E
from . import mlp
from . import strategies as S
from . import variants as V


def mlp_policy(params, mode="sample"):
    def act(obs, env):
        logits = mlp.forward(params, obs.astype(np.float64))
        if mode == "greedy":
            return logits.argmax(1)
        lp = mlp.log_softmax(logits)
        g = env.rng.gumbel(size=lp.shape)  # Gumbel-max sampling
        return (lp + g).argmax(1)
    return act


def random_policy(obs, env):
    return env.rng.integers(0, E.N_ACTIONS, env.B)


def heuristic_policy(game):
    f = S.HEURISTICS[game]
    return lambda obs, env: f(env)


def evaluate(game, policy, n_episodes=500, seed=12345):
    """Run n_episodes parallel envs; record each env's first finished episode."""
    env = V.make(game, n_episodes, seed=seed)
    obs = env.reset()
    rets = np.full(n_episodes, np.nan)
    for _ in range(E.MAX_STEPS + 1):
        a = policy(obs, env)
        obs, r, done, info = env.step(a)
        new = np.isnan(rets) & done
        rets[new] = info["ep_return"][new]
        if not np.isnan(rets).any():
            break
    return {"mean": float(rets.mean()), "std": float(rets.std()),
            "sem": float(rets.std() / np.sqrt(n_episodes)), "n": n_episodes}
