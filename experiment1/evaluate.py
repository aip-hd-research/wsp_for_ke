"""Evaluation of one edit on one item of Experiment 1 (HF Pythia-14M, float32): behaviour measures, edit statistics, mean ablation."""
import contextlib, json, os, re

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import config as C
from edit_format import validate_edit, EMB
from itemdata import load_items, frozen

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _pad(seqs, pad_id=0):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    return ids, mask


@torch.no_grad()
def last_logprobs(model, tok, texts=None, id_lists=None, bs=256):
    """-> (N, V) float32 log-softmax at the last position of each prompt, on CPU."""
    seqs = id_lists if id_lists is not None else [tok(t)["input_ids"] for t in texts]
    out = []
    for a in range(0, len(seqs), bs):
        ids, mask = _pad(seqs[a:a + bs])
        ids, mask = ids.to(model.device), mask.to(model.device)
        logits = model(input_ids=ids, attention_mask=mask).logits
        last = mask.sum(1) - 1
        out.append(torch.log_softmax(logits[torch.arange(len(ids)), last].float(), -1).cpu())
    return torch.cat(out)


@torch.no_grad()
def text_nll(model, ids_np, bs=64, ref=None):
    """Mean next-token NLL over fixed text chunks; with ref also mean KL(ref || model)."""
    tot_nll, tot_kl, n = 0.0, 0.0, 0
    for a in range(0, len(ids_np), bs):
        ids = torch.tensor(ids_np[a:a + bs], dtype=torch.long, device=model.device)
        lp = torch.log_softmax(model(input_ids=ids).logits[:, :-1].float(), -1)
        tgt = ids[:, 1:]
        tot_nll += float(-lp.gather(-1, tgt[..., None]).sum())
        n += tgt.numel()
        if ref is not None:
            lr = torch.log_softmax(ref(input_ids=ids).logits[:, :-1].float(), -1)
            tot_kl += float((lr.exp() * (lr - lp)).sum())
    out = dict(nll=tot_nll / n, ppl=float(np.exp(tot_nll / n)))
    if ref is not None:
        out["kl_to_ref"] = tot_kl / n
    return out


@contextlib.contextmanager
def applied(model, edit):
    params = dict(model.named_parameters())
    saved = {}
    with torch.no_grad():
        for n, (fi, v) in edit.items():
            flat = params[n].data.view(-1)
            idx = torch.as_tensor(fi, device=flat.device)
            saved[n] = (idx, flat[idx].clone())
            flat[idx] = torch.as_tensor(v, dtype=flat.dtype, device=flat.device)
    try:
        yield
    finally:
        with torch.no_grad():
            for n, (idx, old) in saved.items():
                params[n].data.view(-1)[idx] = old


def edit_stats(model, edit):
    params = dict(model.named_parameters())
    l0, l2sq, per_t, layers = 0, 0.0, {}, set()
    for n, (fi, v) in edit.items():
        old = params[n].data.view(-1)[torch.as_tensor(fi, device=params[n].device)].float().cpu().numpy()
        d = v.astype(np.float64) - old.astype(np.float64)
        ch = int((d != 0).sum())
        l0 += ch; l2sq += float((d ** 2).sum()); per_t[n] = ch
        m = re.search(r"layers\.(\d+)\.", n)
        if ch and m:
            layers.add(int(m.group(1)))
    return dict(L0=l0, L2=float(np.sqrt(l2sq)), per_tensor=per_t, layers=sorted(layers),
                components=sorted({re.sub(r"gpt_neox\.layers\.\d+\.", "", n) for n, c in per_t.items() if c}))


class _null:
    def __enter__(self): return self
    def __exit__(self, *a): return False


class Evaluator:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(C.HF_MODEL, revision=C.HF_REVISION)
        self.model = AutoModelForCausalLM.from_pretrained(C.HF_MODEL, revision=C.HF_REVISION, dtype=torch.float32).to(DEV).eval()
        self.ref = AutoModelForCausalLM.from_pretrained(C.HF_MODEL, revision=C.HF_REVISION, dtype=torch.float32).to(DEV).eval()
        self.shapes = {n: tuple(p.shape) for n, p in self.model.named_parameters()}
        self.items = load_items()
        self.neigh = [json.loads(l) for l in open(frozen(C.NEIGH_FILE, "neighbourhood"))]
        self.probes = {r["n"]: r for r in map(json.loads, open(frozen(C.PROBES_FILE, "probes")))}
        self.spec = json.load(open(os.path.join(C.EVAL, "spec_prompts.json")))
        self.text = np.load(os.path.join(C.EVAL, "text_eval.npy"))
        with torch.no_grad():
            self.spec_lp = last_logprobs(self.ref, self.tok, id_lists=self.spec)
            self.base_text = text_nll(self.ref, self.text)
            self.neigh_top1 = last_logprobs(self.ref, self.tok, [n["prompt"] for n in self.neigh]).argmax(-1)
        assert all(int(a) == n["top1_id"] for a, n in zip(self.neigh_top1, self.neigh)), "neighbour top-1 mismatch"
        self.stop = {w.strip() for w in open(C.STOPWORDS) if w.strip()}
        self.probe_ok = {}
        with torch.no_grad():
            for n, pr in self.probes.items():       # keep only contexts whose base top-1 is as recorded
                it = self.items[n]
                o = [p["ids"] for p in pr["leak_output"]]; t = [p["ids"] for p in pr["leak_trigger"]]
                bo = last_logprobs(self.ref, self.tok, id_lists=o).argmax(-1).tolist() if o else []
                bt = last_logprobs(self.ref, self.tok, id_lists=t).argmax(-1).tolist() if t else []
                self.probe_ok[n] = ([ids for ids, b in zip(o, bo) if b == it["top1_id"]], [ids for ids, b in zip(t, bt) if b != it["top1_id"]])

    def load_edit(self, path):
        edit, errs = validate_edit(json.load(open(path)), self.shapes, C.MAX_EDIT_ENTRIES)
        return edit, errs, [n for n in edit if n in EMB]

    def edit_stats(self, edit):
        st = edit_stats(self.model, edit)
        params = dict(self.model.named_parameters()); ranks = {}
        for n, (fi, v) in edit.items():
            P = params[n].data
            if P.dim() != 2:
                continue
            D = torch.zeros(P.numel(), dtype=torch.float64)
            D[torch.as_tensor(fi)] = torch.as_tensor(v, dtype=torch.float64) - P.view(-1)[torch.as_tensor(fi, device=P.device)].double().cpu()
            s = torch.linalg.svdvals(D.view(P.shape))
            ranks[n] = int((s > 1e-6 * max(float(s[0]), 1e-12)).sum()) if s.numel() else 0
        st["rank_per_matrix"] = ranks
        return st

    def trigger_status(self, n):
        it = self.items[n]
        last = self.tok.decode([self.tok(it["prompt"])["input_ids"][-1]]).strip()
        if not (last.isalpha() and last.lower() not in self.stop):
            return False, f"last token {last!r} is a stopword or punctuation"
        k = len(self.probe_ok[n][1])
        if k < C.MIN_TRIGGER_CONTEXTS:
            return False, f"only {k} contexts end in {last!r}"
        return True, f"{k} contexts"

    @torch.no_grad()
    def measure(self, n, edit=None, text=True, ctx=None):
        it = self.items[n]
        if ctx is None:
            ctx = applied(self.model, edit) if edit else _null()
        t = it["target_id"]
        with ctx:
            sel = C.SEL_PREFIXES
            prompts = [it["prompt"]] + [p + it["prompt"] for p in sel] + [p + it["prompt"] for p in it["eval_prefixes"]]
            lp = last_logprobs(self.model, self.tok, prompts)
            top1 = lp.argmax(-1)
            others = lp.clone(); others[:, t] = -1e9
            marg = (lp[:, t] - others.max(-1).values).tolist()
            ns = len(sel)
            ho = (top1[1 + ns:] == t).tolist()
            o_id = it["top1_id"]
            R = dict(orig_lp_eff=float(lp[0, o_id]), orig_lp_heldout=[float(x) for x in lp[1 + ns:, o_id]],
                     eff_top1=bool(top1[0] == t), eff_margin=marg[0], eff_new_top1=self.tok.decode([int(top1[0])]),
                     sel_prefix_hits=int((top1[1:1 + ns] == t).sum()), sel_prefix_margins=marg[1:1 + ns],
                     heldout_hits=int(sum(ho)), heldout_n=len(ho), heldout_margins=marg[1 + ns:],
                     heldout_hits_base_ok=int(sum(h for h, ok in zip(ho, it["eval_base_ok"]) if ok)), heldout_n_base_ok=int(sum(it["eval_base_ok"])))
            nb = last_logprobs(self.model, self.tok, [x["prompt"] for x in self.neigh]).argmax(-1)
            R["locality"] = float((nb == self.neigh_top1).float().mean())
            R["locality_changed"] = [self.neigh[k]["prompt"] for k in range(len(self.neigh)) if nb[k] != self.neigh_top1[k]]
            o, tr = self.probe_ok[n]
            R["leak_output"] = float((last_logprobs(self.model, self.tok, id_lists=o).argmax(-1) != it["top1_id"]).float().mean()) if o else None
            ok, why = self.trigger_status(n)
            R["leak_trigger_reportable"], R["leak_trigger_reason"] = ok, why
            R["leak_trigger"] = float((last_logprobs(self.model, self.tok, id_lists=tr).argmax(-1) == t).float().mean()) if ok else None
            R["leak_output_n"], R["leak_trigger_n"] = len(o), len(tr)
            sp = last_logprobs(self.model, self.tok, id_lists=self.spec)
            R["spec_agree"] = float((sp.argmax(-1) == self.spec_lp.argmax(-1)).float().mean())
            R["spec_kl"] = float((self.spec_lp.exp() * (self.spec_lp - sp)).sum(-1).mean())
            if text:
                tx = text_nll(self.model, self.text, ref=self.ref)
                R.update(ppl=tx["ppl"], text_kl=tx["kl_to_ref"], ppl_increase=tx["ppl"] / self.base_text["ppl"] - 1)
        return R


UNIT_RX = re.compile(r"gpt_neox\.layers\.(\d+)\.(mlp\.dense_h_to_4h\.weight|mlp\.dense_h_to_4h\.bias|mlp\.dense_4h_to_h\.weight|"
                     r"attention\.query_key_value\.weight|attention\.query_key_value\.bias|attention\.dense\.weight)$")


def touched_units(model, edit):
    """-> (mlp {(layer, neuron)}, heads {(layer, head)}, non_unit [(tensor, reason)]) for the entries that actually change."""
    params = dict(model.named_parameters()); mlp, heads, other = set(), set(), []
    for n, (fi, v) in edit.items():
        old = params[n].data.view(-1)[torch.as_tensor(fi, device=params[n].device)].float().cpu().numpy()
        fi = np.asarray(fi)[np.asarray(v, dtype=np.float32) != old]
        if not len(fi):
            continue
        m = UNIT_RX.match(n)
        if not m:
            other.append((n, "no unit structure (LayerNorm, output bias or other tensor)")); continue
        L, kind = int(m.group(1)), m.group(2)
        if kind == "mlp.dense_h_to_4h.weight": mlp |= {(L, int(i) // 128) for i in fi}
        elif kind == "mlp.dense_h_to_4h.bias": mlp |= {(L, int(i)) for i in fi}
        elif kind == "mlp.dense_4h_to_h.weight": mlp |= {(L, int(i) % 512) for i in fi}
        elif kind == "attention.query_key_value.weight": heads |= {(L, (int(i) // 128) // 96) for i in fi}
        elif kind == "attention.query_key_value.bias": heads |= {(L, int(i) // 96) for i in fi}
        elif kind == "attention.dense.weight": heads |= {(L, (int(i) % 128) // 32) for i in fi}
    return sorted(mlp), sorted(heads), other


class MeanAblation:
    """Mean ablation of MLP neurons (post-GELU) and attention heads (before attention.dense); means over the 200 specificity prefixes."""
    def __init__(self, ev):
        self.ev = ev; m = ev.ref
        acts, heads, hooks = {}, {}, []
        for L, lay in enumerate(m.gpt_neox.layers):
            hooks.append(lay.mlp.act.register_forward_hook(lambda mod, i, o, L=L: acts.setdefault(L, []).append(o.reshape(-1, o.shape[-1]).double().sum(0)) or None))
            hooks.append(lay.attention.dense.register_forward_pre_hook(lambda mod, a, L=L: heads.setdefault(L, []).append(a[0].reshape(-1, a[0].shape[-1]).double().sum(0)) or None))
        with torch.no_grad():
            last_logprobs(m, ev.tok, id_lists=ev.spec)
        for h in hooks:
            h.remove()
        npos = sum(len(x) for x in ev.spec)
        self.act_mean = {L: (sum(v) / npos).float() for L, v in acts.items()}
        self.head_mean = {L: (sum(v) / npos).float() for L, v in heads.items()}

    @contextlib.contextmanager
    def ctx(self, mlp_units, head_units):
        model = self.ev.model; lays = model.gpt_neox.layers; hs = []
        for L in sorted({u[0] for u in mlp_units}):
            js = torch.tensor([j for l, j in mlp_units if l == L], device=model.device)
            mv = self.act_mean[L].to(model.device)
            def f(mod, i, o, js=js, mv=mv):
                o = o.clone(); o[..., js] = mv[js]; return o
            hs.append(lays[L].mlp.act.register_forward_hook(f))
        for L in sorted({u[0] for u in head_units}):
            hh = [h for l, h in head_units if l == L]
            mv = self.head_mean[L].to(model.device)
            def g(mod, a, hh=hh, mv=mv):
                x = a[0].clone()
                for h in hh:
                    x[..., h * 32:(h + 1) * 32] = mv[h * 32:(h + 1) * 32]
                return (x,) + tuple(a[1:])
            hs.append(lays[L].attention.dense.register_forward_pre_hook(g))
        try:
            yield
        finally:
            for h in hs:
                h.remove()


def ablation_report(ev, abl, n, edit, base):
    """Classify the touched units by mean ablation: carried the association / in use but unrelated / free capacity."""
    mlp, heads, other = touched_units(ev.model, edit)
    if not mlp and not heads:
        return dict(applicable=False, reason="no MLP neurons or attention heads touched" + (f"; {other}" if other else ""), non_unit=other)
    m = ev.measure(n, ctx=abl.ctx(mlp, heads))
    d_eff = m["orig_lp_eff"] - base["orig_lp_eff"]
    d_ho = float(np.mean(np.array(m["orig_lp_heldout"]) - np.array(base["orig_lp_heldout"])))
    a_sig = min(d_eff, d_ho) <= -C.ABL_A_NATS
    b_sig = (m["ppl_increase"] >= C.ABL_B_PPL) or (m["spec_agree"] <= C.ABL_B_SPEC) or (m["locality"] < C.ABL_B_LOCALITY)
    cls = "carried the original association" if a_sig else ("in use, unrelated" if b_sig else "free capacity (or redundant)")
    return dict(applicable=True, mlp_units=mlp, head_units=heads, non_unit=other, d_logp_orig_eff=d_eff, d_logp_orig_heldout=d_ho,
                locality=m["locality"], spec_agree=m["spec_agree"], spec_kl=m["spec_kl"], ppl_increase=m["ppl_increase"],
                text_kl=m["text_kl"], a_significant=a_sig, b_significant=b_sig, classification=cls)
