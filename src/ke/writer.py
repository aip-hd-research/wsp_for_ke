"""Writer (App. D.2; code name CMEQ): ROME's rank-one update of one MLP output projection with a value v* fitted under
KL terms on N_rel, N_ment, N_stmt and E (objective in config.py); disjoint=True (CMEQD) avoids every test template."""
import os, random
import torch
import torch.nn.functional as F
from . import config as C, data as D
from .common import DEV, request_of, thirdparty
from . import evaluate as E

MENTIONS = ["{} was mentioned earlier.", "We talked about {} yesterday.", "Here is some news about {}.", "This page is about {}.",
            "Let me tell you something about {}.", "Yesterday I heard a talk on {}.", "{} came up in the conversation.",
            "Everybody knows {}."]


def rome_hparams(layer):
    tp = thirdparty()
    hp = tp["rome"].ROMEHyperParams.from_json(os.path.join(C.ALPHAEDIT, "hparams/ROME/gpt2-xl.json"))
    hp.layers = [layer]; hp.stats_dir = C.STATS_DIR
    return hp


def context_templates(model, tok, rome_hp):
    """ROME's context prefixes, sampled once per process with the torch seed of the first edited record."""
    from rome.rome_main import get_context_templates
    return get_context_templates(model, tok, rome_hp.context_template_length_params)


def query_otherrel(rec, n, tag, seed):
    q = rec["requested_rewrite"]["prompt"]
    qs = sorted(t for t in D.zsre_rephrase_templates() if t != q and t.count("{}") == 1)
    rng = random.Random(f"{tag}:{seed}:{rec['case_id']}")
    return rng.sample(qs, min(n, len(qs)))


def _match(p, t):
    a, b = t.split("{}")
    return p.startswith(a) and p.endswith(b) and len(p) > len(a) + len(b)


def disjoint_templates(rec, ds, base):
    nb = [x if isinstance(x, str) else x["prompt"] for x in rec.get("neighborhood_prompts", [])]
    rel = rec["requested_rewrite"].get("relation_id")
    ok = lambda t: t.count("{}") == 1 and not any(_match(p, t) for p in nb)
    out = [t for t in base if ok(t)]
    if not out and ds == "cf":
        out = [t for t in sorted(D.pool("cf")["tm"].get(rel, [])) if ok(t)]
    if not out:
        P = D.pool(ds); out = [t for r in sorted(P["tm"]) if r != rel for t in P["tm"][r] if ok(t)][:4]
    return out


_EVAL_Q = None


def eval_questions(tok):
    """Edit questions of all zsRE dev and test records."""
    global _EVAL_Q
    if _EVAL_Q is None:
        _EVAL_Q = frozenset(r["requested_rewrite"]["prompt"] for sp in ("dev", "test") for r in D.load("zsre", sp, tok))
    return _EVAL_Q


class Writer:
    name = "Writer"

    def __init__(self, model, tok, layer=None, lam=None, kappa=None, disjoint=False, **kw):
        hp = dict(C.WRITER); hp.update({k: v for k, v in dict(layer=layer, lam=lam, kappa=kappa).items() if v is not None}); hp.update(kw)
        self.m, self.t, self.hp, self.disjoint = model, tok, hp, disjoint
        self.ds = "cf"
        self.rome_hp = rome_hparams(hp["layer"])
        self.touched = [f"transformer.h.{hp['layer']}.mlp.c_proj.weight"]

    # the random.Random seed strings ("cme:...", "fta:...") are those of the reported runs
    def _others(self, rec, n):
        rng = random.Random(f"cme:w:{self.hp['seed']}:{rec['case_id']}")
        return D.other_subjects(rec, self.ds, n, rng), rng

    def rel_templates(self, rec):
        rr = rec["requested_rewrite"]; s = rr["subject"]; rel = rr.get("relation_id")
        if self.ds == "cf":
            tm = [t for t in D.pool(self.ds)["tm"].get(rel, []) if t != rr["prompt"]]
        else:
            tm = [t for t in D.zsre_rephrase_templates().get(rr["prompt"], []) if t != rr["prompt"]]
        ev = [p.strip() for p in rec.get("paraphrase_prompts", [])]
        tm = [t for t in tm if not any(p.endswith(t.format(s).strip()) for p in ev)]
        rng = random.Random(f"cme:pos:{self.hp['seed']}:{rec['case_id']}"); tm = sorted(tm); rng.shuffle(tm)
        return tm[:self.hp["n_rel_templates"]]

    def negatives(self, rec):
        """N_ment, N_stmt, N_rel as (prefix, suffix) pairs around the subject."""
        rr = rec["requested_rewrite"]; s = rr["subject"]; tmpl = rr["prompt"]; rel = rr.get("relation_id")
        n = self.hp["n_neg"]; others, rng = self._others(rec, 2 * n); P = D.pool(self.ds); out = {}
        pre, suf = tmpl.split("{}")
        ments = rng.sample(MENTIONS, len(MENTIONS))
        nt = disjoint_templates(rec, self.ds, [tmpl] + self.rel_templates(rec)) if self.disjoint else [tmpl]
        out["mention"] = []
        for i in range(n):
            mp, ms = ments[i % len(ments)].split("{}")
            out["mention"].append((mp, ms + " " + nt[i % len(nt)].format(others[i])))
        out["stmt"] = [(pre, f"{suf} {rr['target_new']['str']}. {nt[i % len(nt)].format(o)}")
                       for i, o in enumerate(others[n:n + max(2, n // 2)])]
        rels = [r for r in sorted(P["tm"]) if r != rel]
        out["otherrel"] = [tuple(rng.choice(P["tm"][r]).split("{}")) for r in rng.sample(rels, min(n, len(rels)))]
        if self.ds == "zsre":
            out["otherrel"] += [tuple(t.split("{}")) for t in query_otherrel(rec, max(2, n // 2), "cmeq", self.hp["seed"])]
        if self.disjoint:
            te = set(E.otherrel_prompts(rec, self.ds)); evq = eval_questions(self.t) if self.ds == "zsre" else frozenset()
            out["otherrel"] = [(a, b) for a, b in out["otherrel"] if a + s + b not in te and a + "{}" + b not in evq]
        return out

    def fit(self, rec):
        """-> (left, right): Delta W = left right^T (GPT-2 Conv1D layout of c_proj.weight)."""
        from rome.compute_u import compute_u
        from rome.compute_v import get_module_input_output_at_word
        hp = self.hp; tok = self.t; model = self.m; L = hp["layer"]
        req = request_of(rec); s = req["subject"]
        if req["target_new"]["str"][0] != " ":
            req["target_new"]["str"] = " " + req["target_new"]["str"]
        ctx = context_templates(model, tok, self.rome_hp)
        left = compute_u(model, tok, req, self.rome_hp, L, ctx)
        tgt = tok(req["target_new"]["str"])["input_ids"]
        pre, suf = req["prompt"].split("{}")
        pos = [(c.format(pre), suf + tok.decode(tgt[:-1])) for c in ctx]
        for j, t in enumerate(self.rel_templates(rec)):
            a, b = t.split("{}")
            pos += [(c.format(a), b + tok.decode(tgt[:-1])) for c in (ctx[:1] + ctx[1 + 2 * (j % 5):3 + 2 * (j % 5)])]
        ess = [("", " is a")]
        neg = [x for v in self.negatives(rec).values() for x in v] if hp["lam"] > 0 else []
        allp = pos + ess + neg
        texts = [a + s + b for a, b in allp]
        idx = torch.tensor([len(tok(a + s)["input_ids"]) - 1 for a, b in allp], device=DEV)
        enc = tok(texts, return_tensors="pt", padding=True).to(DEV)
        lens = enc["attention_mask"].sum(1); ar = torch.arange(len(texts), device=DEV)
        nP, nE, nN = len(pos), len(ess), len(neg)
        tgt_t = torch.tensor(tgt, device=DEV)
        delta = torch.zeros(model.config.n_embd, device=DEV, requires_grad=True)
        state = {}

        def hook(m, i, o):  # add delta at the last subject token
            if "v0" not in state:
                state["v0"] = o[0, idx[0]].detach().clone()
            o = o.clone(); o[ar, idx] = o[ar, idx] + delta
            return o

        def read(logits):
            lp_pos = F.log_softmax(logits[:nP].float(), -1)
            nll_each = torch.stack([-lp_pos[b, lens[b] - len(tgt) + torch.arange(len(tgt), device=DEV), tgt_t].mean() for b in range(nP)])
            lp_ess = F.log_softmax(logits[nP:nP + nE][torch.arange(nE, device=DEV), idx[nP:nP + nE]].float(), -1)
            lp_neg = F.log_softmax(logits[nP + nE:][torch.arange(nN, device=DEV), lens[nP + nE:] - 1].float(), -1) if nN else None
            return nll_each, lp_ess, lp_neg

        with torch.no_grad():
            _, ess0, neg0 = read(model(**enc).logits)
        opt = torch.optim.Adam([delta], lr=hp["lr"]); hk = model.transformer.h[L].mlp.register_forward_hook(hook)
        try:
            for step in range(hp["steps"]):
                opt.zero_grad()
                nll_each, lp_ess, lp_neg = read(model(**enc).logits)
                nll = nll_each.mean()
                kl_e = (ess0.exp() * (ess0 - lp_ess)).sum(-1).mean()
                kl_n = (neg0.exp() * (neg0 - lp_neg)).sum(-1).mean() if nN else torch.zeros((), device=DEV)
                wd = hp["wd"] * delta.norm() / state["v0"].norm() ** 2
                loss = nll + hp["kappa"] * kl_e + hp["lam"] * kl_n + wd
                if loss.item() < hp["stop"] or step == hp["steps"] - 1:
                    break
                loss.backward(); opt.step()
                with torch.no_grad():
                    mx = hp["clamp"] * state["v0"].norm()
                    if delta.norm() > mx:
                        delta.mul_(mx / delta.norm())
        finally:
            hk.remove()
        delta = delta.detach()
        cur_in, _ = get_module_input_output_at_word(model, tok, L, context_template=req["prompt"], word=s,
                                                    module_template=self.rome_hp.rewrite_module_tmp, fact_token_strategy=self.rome_hp.fact_token)
        right = delta / torch.dot(cur_in, left)
        return left, right, dict(w_nll=float(nll.item()), w_kl_neg=float(kl_n.item()), w_steps=step + 1)

    def apply(self, rec):
        self.ds = "cf" if "relation_id" in rec["requested_rewrite"] else "zsre"
        left, right, info = self.fit(rec)
        with torch.no_grad():
            self.m.transformer.h[self.hp["layer"]].mlp.c_proj.weight.add_(left.unsqueeze(1) @ right.unsqueeze(0))
        return info
