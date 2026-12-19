"""PPO (clipped objective, GAE) in numpy. The critic is a separate MLP, so the exported weights are a pure policy."""
import os, time
import numpy as np

from . import config as C
from . import envs as E
from . import mlp
from . import variants as V


def ckpt_name(k, n_ckpt=C.N_CKPT):
    return f"ckpt_{int(round(k / n_ckpt * 100)):03d}.npz"


def policy_loss_grad(logits, actions, old_logp, adv, clip, ent_coef):
    """L = mean(max(-r A, -clip(r) A)) - ent_coef * mean(H); returns (dL/dlogits, stats)."""
    N = logits.shape[0]
    lp = mlp.log_softmax(logits)
    p = np.exp(lp)
    logp = lp[np.arange(N), actions]
    ratio = np.exp(logp - old_logp)
    unclipped = -ratio * adv
    clipped = -np.clip(ratio, 1 - clip, 1 + clip) * adv
    use_unclipped = unclipped >= clipped
    g_logp = np.where(use_unclipped, -ratio * adv, 0.0) / N
    onehot = np.zeros_like(p); onehot[np.arange(N), actions] = 1
    g = g_logp[:, None] * (onehot - p)
    H = -(p * lp).sum(1)
    g += ent_coef / N * p * (lp + H[:, None])
    stats = dict(pg_loss=float(np.maximum(unclipped, clipped).mean()), entropy=float(H.mean()),
                 clipfrac=float((np.abs(ratio - 1) > clip).mean()),
                 approx_kl=float(((ratio - 1) - np.log(ratio)).mean()))
    return g, stats


def train(game, seed, cfg, outdir, n_ckpt=C.N_CKPT, log_every=10, verbose=True):
    """Save n_ckpt + 1 evenly spaced checkpoints to outdir."""
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(seed)
    pi = mlp.init_params(mlp.POLICY_SIZES, rng)
    vf = mlp.init_params(mlp.VALUE_SIZES, rng)
    opt_pi = mlp.Adam(pi, cfg["lr"]); opt_vf = mlp.Adam(vf, cfg["lr"])
    env = V.make(game, cfg["n_envs"], seed=seed + C.ENV_SEED_OFFSET)
    B, T = cfg["n_envs"], cfg["n_steps"]
    batch = B * T
    n_updates = cfg["total_steps"] // batch
    ckpt_at = {int(round(k / n_ckpt * n_updates)): k for k in range(n_ckpt + 1)}
    mb = batch // cfg["n_minibatches"]

    obs = env.reset()
    buf_obs = np.zeros((T, B, E.OBS_DIM), np.float32)
    buf_a = np.zeros((T, B), np.int64)
    buf_logp = np.zeros((T, B)); buf_r = np.zeros((T, B)); buf_v = np.zeros((T, B))
    buf_done = np.zeros((T, B)); buf_trunc_v = np.zeros((T, B))
    recent = []
    log = open(os.path.join(outdir, "train_log.csv"), "w")
    log.write("update,steps,ep_return_mean,n_eps,pg_loss,v_loss,entropy,approx_kl,clipfrac,lr,sps\n")
    t0 = time.time()

    def ckpt(u):
        mlp.save(pi, os.path.join(outdir, ckpt_name(ckpt_at[u], n_ckpt)))

    if 0 in ckpt_at:
        ckpt(0)
    for u in range(1, n_updates + 1):
        lr = cfg["lr"] * (1 - (u - 1) / n_updates) if cfg["lr_anneal"] else cfg["lr"]
        opt_pi.lr = opt_vf.lr = lr
        for t in range(T):
            x = obs.astype(np.float64)
            logits = mlp.forward(pi, x)
            lp = mlp.log_softmax(logits)
            a = (lp + rng.gumbel(size=lp.shape)).argmax(1)
            v = mlp.forward(vf, x)[:, 0]
            nobs, r, done, info = env.step(a)
            buf_obs[t] = obs; buf_a[t] = a; buf_logp[t] = lp[np.arange(B), a]
            buf_v[t] = v; buf_r[t] = r; buf_done[t] = done
            # time-limit truncation: bootstrap with V of the current state (the terminal obs is replaced by the reset obs)
            buf_trunc_v[t] = np.where(info["truncated"], v, 0.0)
            fin = ~np.isnan(info["ep_return"])
            recent.extend(info["ep_return"][fin].tolist())
            obs = nobs
        last_v = mlp.forward(vf, obs.astype(np.float64))[:, 0]
        adv = np.zeros((T, B)); gae = np.zeros(B)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else buf_v[t + 1]
            nonterm = 1.0 - buf_done[t]
            r_t = buf_r[t] + cfg["gamma"] * buf_trunc_v[t]
            delta = r_t + cfg["gamma"] * nv * nonterm - buf_v[t]
            gae = delta + cfg["gamma"] * cfg["gae_lambda"] * nonterm * gae
            adv[t] = gae
        ret = adv + buf_v
        X = buf_obs.reshape(batch, -1).astype(np.float64)
        A_ = buf_a.reshape(-1); OLP = buf_logp.reshape(-1)
        ADV = adv.reshape(-1); RET = ret.reshape(-1)
        st_acc = []
        for ep in range(cfg["n_epochs"]):
            perm = rng.permutation(batch)
            for k in range(cfg["n_minibatches"]):
                idx = perm[k * mb:(k + 1) * mb]
                adv_mb = ADV[idx]
                if cfg["norm_adv"]:
                    adv_mb = (adv_mb - adv_mb.mean()) / (adv_mb.std() + 1e-8)
                logits, c = mlp.forward(pi, X[idx], cache=True)
                g, st = policy_loss_grad(logits, A_[idx], OLP[idx], adv_mb, cfg["clip"], cfg["ent_coef"])
                gp, _ = mlp.clip_grads(mlp.backward(pi, c, g), cfg["max_grad_norm"])
                opt_pi.step(pi, gp)
                vpred, cv = mlp.forward(vf, X[idx], cache=True)
                err = vpred[:, 0] - RET[idx]
                gv, _ = mlp.clip_grads(mlp.backward(vf, cv, (err / len(idx))[:, None]), cfg["max_grad_norm"])
                opt_vf.step(vf, gv)
                st["v_loss"] = float(0.5 * (err ** 2).mean())
                st_acc.append(st)
        if u in ckpt_at:
            ckpt(u)
        if u % log_every == 0 or u == n_updates:
            m = {k: np.mean([s[k] for s in st_acc]) for k in st_acc[0]}
            er = float(np.mean(recent)) if recent else float("nan")
            sps = u * batch / (time.time() - t0)
            log.write(f"{u},{u*batch},{er:.4f},{len(recent)},{m['pg_loss']:.5f},{m['v_loss']:.5f},"
                      f"{m['entropy']:.4f},{m['approx_kl']:.5f},{m['clipfrac']:.4f},{lr:.3e},{sps:.0f}\n")
            log.flush()
            if verbose:
                print(f"[{game} s{seed}] u{u}/{n_updates} steps={u*batch} ret={er:.2f} ent={m['entropy']:.3f} "
                      f"kl={m['approx_kl']:.4f} sps={sps:.0f}", flush=True)
            recent = []
    log.close()
    return pi, n_updates * batch, time.time() - t0
