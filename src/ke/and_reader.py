"""Writer + AND reader (App. D.2; code name FTAN0): after the Writer, one gated neuron is added to the MLP of layer 47;
gate z = w^T x + b from one direction per AND condition, payload fitted by NLL of o* on P plus KL on the negatives."""
import random
import torch
import torch.nn.functional as F
from . import config as C, data as D
from .common import DEV
from .writer import MENTIONS, Writer, context_templates, query_otherrel, rome_hparams


def widen_mlp(mlp, extra=1):
    """Append `extra` zero neurons to a GPT-2 MLP; returns the first new index."""
    if getattr(mlp, "_widened", 0) >= extra:
        return mlp.c_fc.nf - extra
    fc, pr = mlp.c_fc, mlp.c_proj
    d, n = fc.weight.shape
    with torch.no_grad():
        fc.weight = torch.nn.Parameter(torch.cat([fc.weight, fc.weight.new_zeros(d, extra)], 1))
        fc.bias = torch.nn.Parameter(torch.cat([fc.bias, fc.bias.new_zeros(extra)]))
        pr.weight = torch.nn.Parameter(torch.cat([pr.weight, pr.weight.new_zeros(extra, pr.weight.shape[1])], 0))
    fc.nf = n + extra
    mlp._widened = extra
    return n


class WriterAND:
    name = "WriterAND"

    def __init__(self, model, tok, writer=None, **kw):
        self.m, self.t = model, tok
        self.hp = dict(C.AND_READER); self.hp.update(kw)
        self.writer = Writer(model, tok, **(writer or {}))
        self.rome_hp = rome_hparams(self.writer.hp["layer"])
        L, Lw = self.hp["layer"], self.writer.hp["layer"]
        self.touched = sorted({f"transformer.h.{Lw}.mlp.c_proj.weight", f"transformer.h.{L}.mlp.c_proj.weight",
                               f"transformer.h.{L}.mlp.c_fc.weight", f"transformer.h.{L}.mlp.c_fc.bias"})
        self.j = widen_mlp(self.m.transformer.h[L].mlp)
        self._gen = {}

    def gate_neuron(self):
        """(layer, index) of the added neuron; its c_fc output is the gate pre-activation z."""
        return self.hp["layer"], self.j

    def _rel_templates(self, rec):
        rr = rec["requested_rewrite"]; rel = rr.get("relation_id"); s = rr["subject"]
        if self.ds == "cf":
            tm = [t for t in D.pool("cf")["tm"].get(rel, []) if t != rr["prompt"]]
        else:
            tm = [t for t in D.zsre_rephrase_templates().get(rr["prompt"], []) if t != rr["prompt"]]
        tm = [t for t in tm if t.count("{}") == 1]
        ev = [p.strip() for p in rec.get("paraphrase_prompts", [])]
        tm = [t for t in tm if not any(p.endswith(t.format(s).strip()) for p in ev)]
        rng = random.Random(f"fta:rel:{self.hp['seed']}:{rec['case_id']}"); tm = sorted(tm); rng.shuffle(tm)
        return tm[:self.hp["n_rel_templates"]]

    def _sets(self, rec, ctx=None):
        rr = rec["requested_rewrite"]; s = rr["subject"]; tmpl = rr["prompt"]; rel = rr.get("relation_id")
        hp = self.hp; P = D.pool(self.ds); rng = random.Random(f"fta:{hp['seed']}:{rec['case_id']}")
        ctx = ctx or context_templates(self.m, self.t, self.rome_hp); n = hp["n_neg"]
        tmpls = [tmpl] + self._rel_templates(rec)
        pos = [c.format(tmpl.format(s)) for c in ctx]
        for j, t in enumerate(tmpls[1:]):
            pre = [ctx[0]] + [ctx[1 + (j * hp["n_prefix"] + i) % (len(ctx) - 1)] for i in range(hp["n_prefix"] - 1)]
            pos += [c.format(t.format(s)) for c in pre]
        others = D.other_subjects(rec, self.ds, 2 * n, rng)
        out = dict(pos=pos)
        out["othersubj"] = [tmpls[i % len(tmpls)].format(o) for i, o in enumerate(others[:n])]
        rels = [r for r in sorted(P["tm"]) if r != rel]
        out["otherrel"] = [rng.choice(P["tm"][r]).format(s) for r in rng.sample(rels, min(n, len(rels)))]
        ments = rng.sample(MENTIONS, len(MENTIONS))
        out["mention"] = [f"{ments[i % len(ments)].format(s)} {tmpls[i % len(tmpls)].format(o)}" for i, o in enumerate(others[n:])]
        stmt = f"{tmpl.format(s)} {rr['target_new']['str']}."
        out["stmt"] = [f"{stmt} {tmpls[i % len(tmpls)].format(o)}" for i, o in enumerate(others[n:n + max(2, n // 2)])]
        out["essence"] = [f"{s} is a", f"{s} is", f"{s} was", f"The story of {s}", f"{s} has"]
        if self.ds == "zsre":
            out["otherrel"] += [t.format(s) for t in query_otherrel(rec, n, "ftaq", hp["seed"])]
        out["post"] = [f"{p} {rr['target_new']['str']}" for p in pos]
        return out

    @torch.no_grad()
    def _last_lp(self, prompts, bs=32):
        out = []
        for j in range(0, len(prompts), bs):
            enc = self.t(prompts[j:j + bs], return_tensors="pt", padding=True).to(DEV)
            lg = self.m(**enc).logits; last = enc["attention_mask"].sum(1) - 1
            out.append(F.log_softmax(lg[torch.arange(len(last)), last].float(), -1))
        return torch.cat(out)

    @torch.no_grad()
    def _xhat(self, prompts, last_only=True, bs=32):
        """ln_2 output at the reader layer: last token only, or all non-padding positions (list per prompt)."""
        mlp = self.m.transformer.h[self.hp["layer"]].mlp; cap = []; out = []
        hk = mlp.register_forward_hook(lambda m, i, o: cap.append(i[0].detach()))
        try:
            for j in range(0, len(prompts), bs):
                enc = self.t(prompts[j:j + bs], return_tensors="pt", padding=True).to(DEV)
                cap.clear(); self.m.transformer(**enc)
                n = enc["attention_mask"].sum(1)
                for b in range(len(n)):
                    out.append(cap[0][b, n[b] - 1:n[b]] if last_only else cap[0][b, :n[b]])
        finally:
            hk.remove()
        return out

    def _generic(self):
        """Generic-text statistics, computed once per process on the model with the first record's writer edit applied."""
        if "X" not in self._gen:
            recs = D.load("cf", "pool"); rng = random.Random(self.hp["generic_seed"]); recs = rng.sample(recs, self.hp["n_generic"])
            prompts = [p for r in recs for p in r["paraphrase_prompts"]]
            self._gen["X"] = torch.cat(self._xhat(prompts, last_only=False)).float()
            G = self._gen["X"]; d = G.shape[1]
            Sg = torch.cov(G.T); self._gen["Sg"] = Sg + self.hp["rho"] * Sg.diagonal().mean() * torch.eye(d, device=DEV)
        return self._gen["X"], self._gen["Sg"]

    def _features(self, sets, Ww):
        pos = sets["pos"]; keys = ("otherrel", "othersubj", "mention", "stmt", "essence")
        Xp = torch.cat(self._xhat(pos)).float()
        groups = {k: torch.cat(self._xhat(sets[k])).float() for k in keys if k in self.hp["negs"]}
        allp = pos + [x for k in keys for x in sets[k]]
        groups["nonlast"] = torch.cat([x[:-1] for x in self._xhat(allp, last_only=False)]).float()
        Ww_ed = Ww.detach().clone()
        with torch.no_grad():
            Ww.copy_(self._w0)
        groups["noflag"] = torch.cat(self._xhat(pos)).float()
        with torch.no_grad():
            Ww.copy_(Ww_ed)
        plen = [len(self.t(p)["input_ids"]) for p in pos]
        xs = self._xhat(sets["post"], last_only=False)
        groups["post"] = torch.cat([x[n:] for x, n in zip(xs, plen)]).float()
        return Xp, groups

    def _fit_gate(self, Xp, groups):
        hp = self.hp; G, Sg = self._generic()
        f = torch.linalg.solve(Sg, (Xp - groups["noflag"]).mean(0)); f = f / f.norm()
        dirs = [f]
        for k in hp["feats"]:
            v = torch.linalg.solve(Sg, Xp.mean(0) - groups[k].mean(0))
            for u in dirs:
                v = v - (v @ u) * u
            dirs.append(v / v.norm())
        B = torch.stack(dirs, 1)
        g2 = G @ B; mu, sd = g2.mean(0), g2.std(0) + 1e-6
        nz = lambda X: (X @ B - mu) / sd
        P = nz(Xp); Ns = {k: nz(v) for k, v in groups.items()}; Ns["generic"] = nz(G)
        w = torch.zeros(B.shape[1], device=DEV, requires_grad=True); b = torch.zeros(1, device=DEV, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=hp["fit_lr"]); m = hp["margin"]
        for it in range(hp["fit_steps"]):
            opt.zero_grad()
            loss = F.softplus(m - (P @ w + b)).mean()
            loss = loss + sum(F.softplus((N @ w + b) + m).mean() for N in Ns.values()) / len(Ns)
            loss = loss + hp["l2"] * (w ** 2).sum()
            loss.backward(); opt.step()
        w, b = w.detach(), b.detach()
        return B @ (w / sd), b - (w * mu / sd).sum()

    def _payload(self, rec, sets, base_lp, flag_toggle, neuron):
        hp = self.hp; L = hp["layer"]; mod = self.m.transformer.h[L].mlp.c_proj; tok = self.t
        rr = rec["requested_rewrite"]; tgt = tok(" " + rr["target_new"]["str"])["input_ids"]
        pos = sets["pos"]
        ptexts = [p + tok.decode(tgt[:-1]) for p in pos]
        penc = tok(ptexts, return_tensors="pt", padding=True).to(DEV)
        plen = torch.tensor([len(tok(p)["input_ids"]) for p in pos], device=DEV)
        if any(len(tok(t)["input_ids"]) != int(n) - 1 + len(tgt) for t, n in zip(ptexts, plen)):
            # a partial UTF-8 first target token does not survive decode / re-encode: use token ids
            penc = tok.pad({"input_ids": [tok(p)["input_ids"] + tgt[:-1] for p in pos]}, return_tensors="pt").to(DEV)
        lab = plen[:, None] - 1 + torch.arange(len(tgt), device=DEV)[None]
        tgt_t = torch.tensor(tgt, device=DEV)
        # the essence prompts enter the KL twice, both with weight kl_ess
        negn = [k for k in hp["negs"] if k in sets and k != "noflag"] + ["essence"]
        ntexts = [x for k in negn for x in sets[k]]
        nw = torch.tensor([hp["kl_ess"] if k == "essence" else hp["lam_kl"] for k in negn for _ in sets[k]], device=DEV)
        nenc = tok(ntexts, return_tensors="pt", padding=True).to(DEV)
        nlast = nenc["attention_mask"].sum(1) - 1
        nbase = torch.cat([base_lp[k] for k in negn])
        fenc = tok(pos, return_tensors="pt", padding=True).to(DEV); flast = fenc["attention_mask"].sum(1) - 1
        with torch.no_grad():
            cap = []
            hk = mod.register_forward_hook(lambda m, i, o: cap.append(o.detach()))
            self.m.transformer(**penc); hk.remove()
            base_norm = cap[0][torch.arange(len(pos)), plen - 1].norm(dim=-1).mean()
        delta = torch.zeros(self.m.config.n_embd, device=DEV, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=hp["lr"])
        state = {}
        hk = self.m.transformer.h[L].mlp.register_forward_hook(lambda m, i, o: o + neuron(i[0], state["d"]))
        CH = hp["chunk"]; tgt3 = tgt_t[None, :, None]

        def run_pos(bs):
            sub = {k: v[bs] for k, v in penc.items()}
            hs = self.m.transformer(**sub).last_hidden_state[torch.arange(len(lab[bs]), device=DEV)[:, None], lab[bs]]
            lp = F.log_softmax(self.m.lm_head(hs).float(), -1)
            return -lp.gather(-1, tgt3.expand(len(lab[bs]), -1, 1)).mean(-1).mean(-1).sum()

        def run_last(enc, last, bs):
            sub = {k: v[bs] for k, v in enc.items()}
            h = self.m.transformer(**sub).last_hidden_state[torch.arange(len(last[bs]), device=DEV), last[bs]]
            return F.log_softmax(self.m.lm_head(h).float(), -1)

        try:
            for step in range(hp["steps"]):
                opt.zero_grad()
                last_step = step == hp["steps"] - 1
                nll_v = kln_v = klf_v = 0.0
                for j in range(0, len(pos), CH):
                    state["d"] = delta; bs = slice(j, j + CH)
                    l = run_pos(bs) / len(pos)
                    nll_v += l.item()
                    if not last_step:
                        l.backward()
                for j in range(0, len(ntexts), CH):
                    state["d"] = delta; bs = slice(j, j + CH)
                    ln = run_last(nenc, nlast, bs)
                    l = (nw[bs] * (nbase[bs].exp() * (nbase[bs] - ln)).sum(-1)).sum() / len(ntexts)
                    kln_v += l.item()
                    if not last_step:
                        l.backward()
                flag_toggle(False)  # positives without the writer: unchanged
                try:
                    for j in range(0, len(pos), CH):
                        state["d"] = delta; bs = slice(j, j + CH)
                        lf = run_last(fenc, flast, bs)
                        l = hp["lam_kl"] * (base_lp["noflag"][bs].exp() * (base_lp["noflag"][bs] - lf)).sum(-1).sum() / len(pos)
                        klf_v += l.item()
                        if not last_step:
                            l.backward()
                finally:
                    flag_toggle(True)
                state["d"] = delta
                wd = hp["wd"] * state["d"].norm() ** 2 / base_norm ** 2
                if last_step or (nll_v < hp["stop"] and kln_v + klf_v < hp["stop"]):
                    break
                wd.backward(); opt.step()
                with torch.no_grad():
                    mx = hp["clamp"] * base_norm
                    if delta.norm() > mx:
                        delta.mul_(mx / delta.norm())
        finally:
            hk.remove()
        return delta.detach(), dict(r_nll=nll_v, r_kl_neg=kln_v, r_kl_noflag=klf_v, r_steps=step + 1)

    def apply(self, rec):
        self.ds = "cf" if "relation_id" in rec["requested_rewrite"] else "zsre"
        L = self.hp["layer"]
        sets = self._sets(rec); pos = sets["pos"]
        base_lp = {k: self._last_lp(v) for k, v in sets.items() if k != "pos"}
        base_lp["noflag"] = self._last_lp(pos)
        Ww = self.m.transformer.h[self.writer.hp["layer"]].mlp.c_proj.weight
        self._w0 = Ww.detach().clone()
        info = self.writer.apply(rec)
        Xp, groups = self._features(sets, Ww)
        w_raw, b_raw = self._fit_gate(Xp, groups)
        mlp = self.m.transformer.h[L].mlp; act = mlp.act

        def neuron(x, d):
            return act(x @ w_raw + b_raw)[..., None] * d

        saved = {}

        def toggle(on):
            with torch.no_grad():
                if not on:
                    saved["w"] = Ww.detach().clone(); Ww.copy_(self._w0)
                else:
                    Ww.copy_(saved["w"])

        delta, vi = self._payload(rec, sets, base_lp, toggle, neuron)
        info.update(vi)
        with torch.no_grad():
            mlp.c_fc.weight[:, self.j] = w_raw; mlp.c_fc.bias[self.j] = b_raw; mlp.c_proj.weight[self.j] = delta
        return info
