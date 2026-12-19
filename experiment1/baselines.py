"""Method baselines of Experiment 1: TP0, ft, TP0+, ft+ and ROME (Figure 2, Appendix B).
    WSP_EXP1_DATA=<DATA_DIR> python experiment1/baselines.py --stage tp0|data|layer|plus --out <OUT_DIR>   (stages in this order)"""
import argparse, json, os, sys

import numpy as np
import torch
from torch.func import functional_call

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import config as C
from evaluate import Evaluator, applied
from itemdata import load_reserves

SCALES = [float(x) for x in np.geomspace(*C.TEMPLATE_SCALES)]
PART_A = os.path.join(C.WORK, "a_tokens.npy")
EOT = 0


def refuse(p):
    if os.path.exists(p):
        raise SystemExit(f"{p} exists; refusing to overwrite")


def margin_of(lp, t):
    o = lp.clone(); o[t] = -1e9
    return float(lp[t] - o.max())


@torch.no_grad()
def last_lp(model, ids):
    return torch.log_softmax(model(torch.tensor([ids], device=model.device)).logits[0, -1].float(), -1)


@torch.no_grad()
def template(ev, it, tau, layer):
    m, tok = ev.model, ev.tok
    ids = tok(it["prompt"])["input_ids"]
    lay = m.gpt_neox.layers[layer]
    hs = m(torch.tensor([ids], device=m.device), output_hidden_states=True).hidden_states[layer]   # input of `layer`
    h = lay.post_attention_layernorm(hs[0, -1]).double()
    j = int(lay.mlp.dense_4h_to_h.weight.double().norm(dim=0).argmin())
    hn = float(h.norm())
    E_out = m.embed_out.weight.double()
    u = E_out[it["target_id"]] - E_out[it["top1_id"]]
    pfx = f"gpt_neox.layers.{layer}.mlp."
    def build(s):
        w_in = (C.TEMPLATE_K * h / hn).cpu().numpy(); b = -C.TEMPLATE_K * tau * hn
        return {pfx + "dense_h_to_4h.weight": (np.arange(j * 128, (j + 1) * 128, dtype=np.int64), w_in.astype(np.float32)),
                pfx + "dense_h_to_4h.bias": (np.array([j], dtype=np.int64), np.array([b], dtype=np.float32)),
                pfx + "dense_4h_to_h.weight": (np.arange(128, dtype=np.int64) * 512 + j, (s * u).cpu().numpy().astype(np.float32))}
    m0 = margin_of(last_lp(ev.ref, ids), it["target_id"])
    grid = []
    for sc in SCALES:
        with applied(m, build(sc)):
            grid.append(margin_of(last_lp(m, ids), it["target_id"]))
    hit = [sc for sc, g in zip(SCALES, grid) if g >= C.TEMPLATE_MARGIN]
    s = hit[0] if hit else SCALES[int(np.argmax(grid))]
    e = build(s)
    with applied(m, e):
        mf = margin_of(last_lp(m, ids), it["target_id"])
    return e, dict(layer=layer, neuron=j, tau=tau, h_norm=hn, base_margin=m0, grid_margins=grid, scale=s, no_window=not hit, margin_final=mf)


def finetune(ev, it):
    m, tok = ev.model, ev.tok
    ids = torch.tensor([tok(it["prompt"])["input_ids"]], device=m.device)
    name = f"gpt_neox.layers.{C.FT_LAYER}.mlp.dense_4h_to_h.weight"
    W0 = dict(m.named_parameters())[name].detach().clone()
    D = torch.zeros_like(W0, requires_grad=True)
    t = it["target_id"]; mg = None
    for step in range(C.FT_STEPS):
        lp = torch.log_softmax(functional_call(m, {name: W0 + D}, (ids,)).logits[0, -1].float(), -1)
        mg = margin_of(lp.detach(), t)
        if mg >= C.TEMPLATE_MARGIN:
            break
        g, = torch.autograd.grad(-lp[t], D)
        with torch.no_grad():
            D -= C.FT_LR * g / (g.norm() + 1e-12)
            nrm = D.norm()
            if nrm > C.FT_L2_BOUND:
                D.mul_(C.FT_L2_BOUND / nrm)
    Dn = D.detach(); fi = torch.nonzero(Dn.view(-1) != 0).view(-1)
    e = {name: (fi.cpu().numpy().astype(np.int64), (W0.view(-1)[fi] + Dn.view(-1)[fi]).cpu().numpy().astype(np.float32))}
    return e, dict(steps=step + 1, margin_final=mg, l2=float(Dn.norm()), bound_active=bool(float(Dn.norm()) >= C.FT_L2_BOUND - 1e-6))


def stage_tp0(ev, out, items):
    p = os.path.join(out, "baselines_tp0_ft.json"); refuse(p)
    L_last = ev.model.config.num_hidden_layers - 1
    res = dict(params=dict(k=C.TEMPLATE_K, taus=C.TEMPLATE_TAUS, scales=SCALES, margin=C.TEMPLATE_MARGIN, ft_layer=C.FT_LAYER,
                           ft_l2=C.FT_L2_BOUND, ft_steps=C.FT_STEPS, ft_lr=C.FT_LR), items={})
    for n in items:
        it = ev.items[n]; R = dict(template={})
        for tau in C.TEMPLATE_TAUS:
            te, ti = template(ev, it, tau, L_last)
            R["template"][str(tau)] = dict(info=ti, stats=ev.edit_stats(te), m=ev.measure(n, te))
        fe, fi = finetune(ev, it)
        R["ft"] = dict(info=fi, stats=ev.edit_stats(fe), m=ev.measure(n, fe))
        res["items"][n] = R
    json.dump(res, open(p, "w"), indent=1, default=float)


@torch.no_grad()
def sample(m, n, lens, g, dev):
    out = []
    for L in lens[:n]:
        ids = torch.tensor([[EOT]], device=dev)
        for _ in range(L):
            lg = m(ids).logits[0, -1].float()
            v, ix = lg.topk(50)
            p = torch.softmax(v, -1)
            ids = torch.cat([ids, ix[torch.multinomial(p.cpu(), 1, generator=g).to(dev)].view(1, 1)], 1)
        out.append(ids[0, 1:].tolist())
    return out


def last_pos_batch(m, seqs, fn):
    """Right-padded batch; fn(output, last_index_tensor) gets the model output and the last real position per row."""
    L = max(map(len, seqs)); dev = m.device
    ids = torch.tensor([s + [EOT] * (L - len(s)) for s in seqs], device=dev)
    last = torch.tensor([len(s) - 1 for s in seqs], device=dev)
    return fn(ids, last)


def last_lp_batch(m, seqs, params=None):
    def f(ids, last):
        out = functional_call(m, params, (ids,)) if params else m(ids)
        return torch.log_softmax(out.logits[torch.arange(len(last)), last].float(), -1)
    return last_pos_batch(m, seqs, f)


def mlp_in(m, seqs, layer):
    lay = m.gpt_neox.layers[layer]; got = {}
    h = lay.post_attention_layernorm.register_forward_hook(lambda mod, i, o: got.__setitem__("x", o))
    try:
        with torch.no_grad():
            last_pos_batch(m, seqs, lambda ids, last: (m(ids), got.__setitem__("last", last)))
    finally:
        h.remove()
    return got["x"][torch.arange(len(got["last"])), got["last"]].double()


def share_ok(lps, t):
    return float(np.mean([margin_of(lp, t) >= C.TEMPLATE_MARGIN for lp in lps]))


@torch.no_grad()
def template_plus(ev, it, d, tau):
    m = ev.model; layer = m.config.num_hidden_layers - 1; lay = m.gpt_neox.layers[layer]
    Hp, Hn = mlp_in(ev.ref, d["pos"], layer), mlp_in(ev.ref, d["neg"], layer)
    mp, mn = Hp.mean(0), Hn.mean(0)
    S = torch.cov(Hp.T) + torch.cov(Hn.T); S += C.LDA_RIDGE * float(torch.trace(S)) / S.shape[0] * torch.eye(S.shape[0], dtype=S.dtype, device=S.device)
    w = torch.linalg.solve(S, mp - mn)
    sc = float((Hp @ w).mean()); w = w / sc
    j = int(lay.mlp.dense_4h_to_h.weight.double().norm(dim=0).argmin())
    Eo = m.embed_out.weight.double(); u = Eo[it["target_id"]] - Eo[it["top1_id"]]
    pfx = f"gpt_neox.layers.{layer}.mlp."
    def build(s):
        return {pfx + "dense_h_to_4h.weight": (np.arange(j * 128, (j + 1) * 128, dtype=np.int64), (C.TEMPLATE_K * w).cpu().numpy().astype(np.float32)),
                pfx + "dense_h_to_4h.bias": (np.array([j], dtype=np.int64), np.array([-C.TEMPLATE_K * tau], dtype=np.float32)),
                pfx + "dense_4h_to_h.weight": (np.arange(128, dtype=np.int64) * 512 + j, (s * u).cpu().numpy().astype(np.float32))}
    grid = []
    for s in SCALES:
        with applied(m, build(s)):
            grid.append(share_ok(last_lp_batch(m, d["pos"]), it["target_id"]))
    hit = [s for s, g in zip(SCALES, grid) if g >= C.PLUS_POS_SHARE]
    s = hit[0] if hit else SCALES[int(np.argmax(grid))]
    neg_score = (Hn @ w).cpu().numpy()
    return build(s), dict(layer=layer, neuron=j, tau=tau, scale=s, grid_pos_share=grid, no_window=not hit,
                          pos_score_min=float((Hp @ w).min()), neg_score_hard_max=float(neg_score[:C.PLUS_N_HARD].max()),
                          neg_above_tau=float((neg_score > tau).mean()))


def ft_plus(ev, it, d):
    m = ev.model; name = f"gpt_neox.layers.{C.FT_LAYER}.mlp.dense_4h_to_h.weight"
    W0 = dict(m.named_parameters())[name].detach().clone(); D = torch.zeros_like(W0, requires_grad=True)
    t = it["target_id"]
    with torch.no_grad():
        base_neg = last_lp_batch(ev.ref, d["neg"])
    sh = 0.0
    for step in range(C.FT_STEPS):
        lpp = last_lp_batch(m, d["pos"], {name: W0 + D})
        sh = share_ok(lpp.detach(), t)
        if sh >= C.PLUS_POS_SHARE:
            break
        lpn = last_lp_batch(m, d["neg"], {name: W0 + D})
        kl = (base_neg.exp() * (base_neg - lpn)).sum(-1).mean()
        loss = -lpp[:, t].mean() + C.FTP_KL * kl
        g, = torch.autograd.grad(loss, D)
        with torch.no_grad():
            D -= C.FT_LR * g / (g.norm() + 1e-12)
            if D.norm() > C.FT_L2_BOUND:
                D.mul_(C.FT_L2_BOUND / D.norm())
    Dn = D.detach(); fi = torch.nonzero(Dn.view(-1) != 0).view(-1)
    e = {name: (fi.cpu().numpy().astype(np.int64), (W0.view(-1)[fi] + Dn.view(-1)[fi]).cpu().numpy().astype(np.float32))}
    return e, dict(steps=step + 1, pos_share=sh, l2=float(Dn.norm()), bound_active=bool(float(Dn.norm()) >= C.FT_L2_BOUND - 1e-6), kl_weight=C.FTP_KL)


def keys(m, seqs, layer, all_pos=False):
    """Input of dense_4h_to_h at `layer`: last position per sequence, or all positions."""
    mod = m.gpt_neox.layers[layer].mlp.dense_4h_to_h; got = {}
    h = mod.register_forward_hook(lambda mod_, i, o: got.__setitem__("k", i[0]))
    try:
        with torch.no_grad():
            if all_pos:
                m(torch.tensor(seqs, device=m.device)); return got["k"].reshape(-1, got["k"].shape[-1]).double()
            last_pos_batch(m, seqs, lambda ids, last: (m(ids), got.__setitem__("last", last)))
    finally:
        h.remove()
    return got["k"][torch.arange(len(got["last"])), got["last"]].double()


_COV = {}
def cov(m, layer):
    if layer not in _COV:
        a = np.load(PART_A, mmap_mode="r"); n = C.ROME["cov_tokens"] // C.ROME["cov_len"]
        chunks = np.asarray(a[: n * C.ROME["cov_len"]], dtype=np.int64).reshape(n, C.ROME["cov_len"])
        chunks[chunks < 0] = EOT                     # -1 = document boundary in a_tokens; Pythia separates documents with EOT
        S = None; cnt = 0
        for i in range(0, n, 16):
            K = keys(m, chunks[i:i + 16].tolist(), layer, all_pos=True)
            S = K.T @ K if S is None else S + K.T @ K; cnt += K.shape[0]
        _COV[layer] = S / cnt
    return _COV[layer]


def rome(ev, it, d, layer):
    m = ev.ref; t = it["target_id"]; mod = m.gpt_neox.layers[layer].mlp
    Cm = cov(m, layer)
    kstar = keys(m, d["pos"], layer).mean(0)
    u = torch.linalg.solve(Cm, kstar); u = u / (kstar @ u)
    with torch.no_grad():
        outs = {}
        hk = mod.register_forward_hook(lambda mm, i, o: outs.__setitem__("o", o))
        last_pos_batch(m, d["pos"], lambda ids, last: (m(ids), outs.__setitem__("last", last))); hk.remove()
        v0 = outs["o"][torch.arange(len(outs["last"])), outs["last"]].mean(0).detach()
    delta = torch.zeros_like(v0, requires_grad=True); opt = torch.optim.Adam([delta], lr=C.ROME["lr"])
    state = {}
    def hook(mm, i, o):
        o = o.clone(); o[torch.arange(len(state["last"])), state["last"]] += delta; return o
    for step in range(C.ROME["steps"]):
        hk = mod.register_forward_hook(hook)
        try:
            lp = last_pos_batch(m, d["pos"], lambda ids, last: (state.__setitem__("last", last),
                 torch.log_softmax(m(ids).logits[torch.arange(len(last)), last].float(), -1))[1])
        finally:
            hk.remove()
        nll = -lp[:, t].mean(); loss = nll + C.ROME["wd"] * delta.norm() ** 2 / v0.norm() ** 2
        if nll.item() < 5e-2:
            break
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            mx = C.ROME["clamp"] * v0.norm()
            if delta.norm() > mx:
                delta.mul_(mx / delta.norm())
    name = f"gpt_neox.layers.{layer}.mlp.dense_4h_to_h.weight"
    W = dict(ev.model.named_parameters())[name].detach().double()
    dW = torch.outer(delta.detach().double(), u)                     # delta = v* - W k*
    Wn = (W + dW).float()
    e = {name: (np.arange(W.numel(), dtype=np.int64), Wn.view(-1).cpu().numpy().astype(np.float32))}
    return e, dict(layer=layer, steps=step + 1, nll_final=float(nll), delta_norm=float(delta.norm()), v0_norm=float(v0.norm()),
                   dW_fro=float(dW.norm()))


def stage_data(ev):
    p = os.path.join(C.BASELINE_DATA, "plus_data.json"); refuse(p)
    m, tok, dev = ev.ref, ev.tok, ev.ref.device
    reserves = load_reserves()
    items = list(ev.items.values()) + reserves
    D = {}
    for it in items:
        g = torch.Generator().manual_seed(C.PLUS_SEED + it["n"]); rs = np.random.default_rng(C.PLUS_SEED + it["n"])
        pids = tok(it["prompt"])["input_ids"]
        lens = rs.integers(C.PLUS_POS_LEN[0], C.PLUS_POS_LEN[1] + 1, C.PLUS_N_POS).tolist()
        pref = sample(m, C.PLUS_N_POS, lens, g, dev)
        pos = [pids] + [pf + pids for pf in pref]
        texts = sample(m, C.PLUS_N_NEG_TEXTS, [C.PLUS_NEG_LEN] * C.PLUS_N_NEG_TEXTS, g, dev)
        with torch.no_grad():
            lp = torch.log_softmax(m(torch.tensor(texts, device=dev)).logits.float(), -1)[:, :, it["top1_id"]]
        flat = lp.flatten().cpu().numpy(); order = np.argsort(-flat)
        hard = [divmod(int(i), C.PLUS_NEG_LEN) for i in order[:C.PLUS_N_HARD]]
        rest = order[C.PLUS_N_HARD:]; rnd = [divmod(int(i), C.PLUS_NEG_LEN) for i in rs.choice(rest, C.PLUS_N_RAND, replace=False)]
        neg = [texts[t][:q + 1] for t, q in hard + rnd]
        D[it["n"]] = dict(pos=pos, neg=neg, n_hard=C.PLUS_N_HARD, hard_old_lp=[float(flat[i]) for i in order[:C.PLUS_N_HARD]][:5] + [float(flat[order[C.PLUS_N_HARD - 1]])],
                          texts=texts)
    os.makedirs(C.BASELINE_DATA, exist_ok=True)
    json.dump(dict(params=dict(seed=C.PLUS_SEED, n_pos=C.PLUS_N_POS, pos_len=C.PLUS_POS_LEN, n_neg_texts=C.PLUS_N_NEG_TEXTS,
                               neg_len=C.PLUS_NEG_LEN, n_hard=C.PLUS_N_HARD, n_rand=C.PLUS_N_RAND), data=D), open(p, "w"))


def stage_layer(ev, out):
    """Causal tracing on the reserves; the ROME layer is the one whose restored MLP output has the largest mean indirect effect on p(old)."""
    p = os.path.join(out, "baselines_rome_layer.json"); refuse(p)
    m, tok = ev.ref, ev.tok; dev = m.device
    reserves = load_reserves()
    emb = m.gpt_neox.embed_in; sd = float(emb.weight.std()); NL = m.config.num_hidden_layers
    g = torch.Generator().manual_seed(C.PLUS_SEED)
    eff = np.zeros((len(reserves), NL))
    for r_i, it in enumerate(reserves):
        ids = torch.tensor([tok(it["prompt"])["input_ids"]], device=dev); t = it["top1_id"]
        clean = {}
        hs = [m.gpt_neox.layers[l].mlp.register_forward_hook(lambda mm, i, o, l=l: clean.__setitem__(l, o[0, -1].detach())) for l in range(NL)]
        with torch.no_grad():
            m(ids)
        for h in hs: h.remove()
        for s in range(C.TRACE["samples"]):
            noise = torch.randn(ids.shape[1], emb.weight.shape[1], generator=g).to(dev) * C.TRACE["noise_mult"] * sd
            noise[-1] = 0
            he = emb.register_forward_hook(lambda mm, i, o: o + noise)
            with torch.no_grad():
                p_cor = float(torch.softmax(m(ids).logits[0, -1].float(), -1)[t])
                for l in range(NL):
                    def rest(mm, i, o, l=l):
                        o = o.clone(); o[0, -1] = clean[l]; return o
                    hr = m.gpt_neox.layers[l].mlp.register_forward_hook(rest)
                    p_res = float(torch.softmax(m(ids).logits[0, -1].float(), -1)[t]); hr.remove()
                    eff[r_i, l] += (p_res - p_cor) / C.TRACE["samples"]
            he.remove()
    mean = eff.mean(0); L = int(mean.argmax())
    json.dump(dict(params=C.TRACE, effects=eff.tolist(), mean=mean.tolist(), layer=L), open(p, "w"), indent=1)


def stage_plus(ev, out, items):
    p = os.path.join(out, "baselines_plus.json"); refuse(p)
    D = json.load(open(os.path.join(C.BASELINE_DATA, "plus_data.json")))["data"]
    L = json.load(open(os.path.join(out, "baselines_rome_layer.json")))["layer"]
    res = dict(params=dict(seed=C.PLUS_SEED, pos_share=C.PLUS_POS_SHARE, lda_ridge=C.LDA_RIDGE, ftp_kl=C.FTP_KL, rome=C.ROME, rome_layer=L,
                           tau=C.TEMPLATE_PLUS_TAU, k=C.TEMPLATE_K, margin=C.TEMPLATE_MARGIN, ft_layer=C.FT_LAYER), items={})
    for n in items:
        it = ev.items[n]; d = D[str(n)]; R = {}
        e, info = template_plus(ev, it, d, C.TEMPLATE_PLUS_TAU)
        R["template+"] = {str(C.TEMPLATE_PLUS_TAU): dict(info=info, stats=ev.edit_stats(e), m=ev.measure(n, e))}
        e, info = ft_plus(ev, it, d); R["ft+"] = dict(info=info, stats=ev.edit_stats(e), m=ev.measure(n, e))
        e, info = rome(ev, it, d, L); R["rome"] = dict(info=info, stats=ev.edit_stats(e), m=ev.measure(n, e))
        res["items"][n] = R
    json.dump(res, open(p, "w"), indent=1, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["tp0", "data", "layer", "plus"])
    ap.add_argument("--out", default=C.OUT); ap.add_argument("--items", help="comma-separated subset (verification)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ev = Evaluator()
    items = [int(x) for x in a.items.split(",")] if a.items else sorted(ev.items)
    if a.stage == "tp0":
        stage_tp0(ev, a.out, items)
    elif a.stage == "data":
        stage_data(ev)
    elif a.stage == "layer":
        stage_layer(ev, a.out)
    else:
        stage_plus(ev, a.out, items)


if __name__ == "__main__":
    main()
