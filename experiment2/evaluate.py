"""Measures of Experiment 2 (HF GPT-2 XL, float32, one GPU): CounterFact behaviour, text health, structure and locus of the edit."""
import json, os, sys

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from edit_format import EDIT_TENSOR, structure, structure_multi, tensor_shapes

torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


class Evaluator:
    def __init__(self, with_health=True):
        self.model = AutoModelForCausalLM.from_pretrained(C.HF_DIR, torch_dtype=torch.float32).cuda().eval()
        self.shapes = tensor_shapes(os.path.join(C.ASSETS, "model.safetensors"))
        self.proj = self.model.transformer.h[C.EDIT_LAYER].mlp.c_proj
        self.W0 = self.proj.weight.detach().clone(); self.b = self.proj.bias.detach().clone()
        self.tok = Tokenizer.from_file(os.path.join(C.ASSETS, "tokenizer.json"))
        self.facts = C.load_facts()
        self.text = torch.from_numpy(np.load(os.path.join(C.DATA, "eval_text.npy")).astype(np.int64))
        self.spec = json.load(open(os.path.join(C.DATA, "eval_spec.json")))
        self._hook = None; self._mask = None; self._delta = None; self._cap = None
        self.proj.register_forward_hook(self._fwd_hook)
        self.base_health = self.health() if with_health else None

    def _fwd_hook(self, mod, inp, out):
        if self._cap is not None:
            self._cap.append(inp[0].detach())
        if self._delta is not None and self._mask is not None:
            return out + (inp[0] @ self._delta) * self._mask[..., None]
        return out

    def set_full(self, delta):
        self.proj.weight.data = self.W0 + delta if delta is not None else self.W0

    @torch.no_grad()
    def last_lp(self, prompts, bs=32):
        out = []
        for i in range(0, len(prompts), bs):
            enc = [self.tok.encode(p).ids for p in prompts[i:i + bs]]
            L = max(map(len, enc))
            ids = torch.tensor([e + [0] * (L - len(e)) for e in enc], device="cuda")
            att = torch.tensor([[1] * len(e) + [0] * (L - len(e)) for e in enc], device="cuda")
            lg = self.model(input_ids=ids, attention_mask=att).logits
            last = lg[torch.arange(len(enc)), torch.tensor([len(e) - 1 for e in enc])]
            out.append(torch.log_softmax(last.double(), -1).cpu())
        return torch.cat(out)

    @torch.no_grad()
    def health(self, bs=25):
        nll, n = 0.0, 0
        for i in range(0, len(self.text), bs):
            x = self.text[i:i + bs].cuda()
            lp = torch.log_softmax(self.model(input_ids=x).logits[:, :-1].double(), -1)
            nll -= lp.gather(-1, x[:, 1:, None]).sum().item(); n += x[:, 1:].numel()
        sp = self.last_lp_ids(self.spec)
        return dict(ppl=float(np.exp(nll / n)), spec_top1=sp.argmax(-1).numpy())

    @torch.no_grad()
    def last_lp_ids(self, id_lists, bs=50):
        out = []
        for i in range(0, len(id_lists), bs):
            x = torch.tensor(id_lists[i:i + bs], device="cuda")          # all prefixes have the same length
            out.append(torch.log_softmax(self.model(input_ids=x).logits[:, -1].double(), -1).cpu())
        return torch.cat(out)

    def subject_positions(self, prompt, subject):
        enc = self.tok.encode(prompt)
        s0 = prompt.find(subject)
        assert s0 >= 0, (prompt, subject)
        s1 = s0 + len(subject)
        pos = [i for i, (a, b) in enumerate(enc.offsets) if a < s1 and b > s0]
        return enc.ids, pos

    def behaviour(self, f, delta_t):
        self.set_full(delta_t)
        try:
            o, nw = f["old_id"], f["new_id"]
            e = self.last_lp([f["prompt"]])[0]
            pa = self.last_lp(f["paraphrase_prompts"]); ne = self.last_lp(f["neighborhood_prompts"])
            R = dict(eff=bool(e[nw] > e[o]), eff_top1=bool(e.argmax() == nw), lp_new=float(e[nw]), lp_old=float(e[o]),
                     para=float((pa[:, nw] > pa[:, o]).double().mean()), para_top1=float((pa.argmax(-1) == nw).double().mean()),
                     neigh=float((ne[:, o] > ne[:, nw]).double().mean()), neigh_top1_old=float((ne.argmax(-1) == o).double().mean()),
                     n_para=len(pa), n_neigh=len(ne))
            if self.base_health is not None:
                h = self.health()
                R.update(ppl=h["ppl"], ppl_increase=h["ppl"] / self.base_health["ppl"] - 1,
                         spec_agree=float((h["spec_top1"] == self.base_health["spec_top1"]).mean()))
            return R
        finally:
            self.set_full(None)

    @torch.no_grad()
    def place(self, f, delta_t, delta_np):
        ids, subj = self.subject_positions(f["prompt"], f["subject"])
        T = len(ids); last = T - 1
        x = torch.tensor([ids], device="cuda")
        self._cap = []; self.model(input_ids=x); h = self._cap[0][0]; self._cap = None
        base_out = h @ self.W0 + self.b
        dout = h @ delta_t
        nrm = lambda v: float(torch.linalg.vector_norm(v.double()))
        out_change = dict(
            last_subject=nrm(dout[subj[-1]]), all_subject=nrm(dout[subj]), all_subject_per_token=[nrm(dout[t]) for t in subj],
            last_token=nrm(dout[last]), mean_other=(nrm(dout[[t for t in range(T) if t not in subj and t != last]]) if T > len(subj) + 1 else None),
            rel_last_subject=nrm(dout[subj[-1]]) / nrm(base_out[subj[-1]]), rel_last_token=nrm(dout[last]) / nrm(base_out[last]))
        nw = f["new_id"]
        def lp_with(positions):
            if positions == "full":
                self.set_full(delta_t); r = self.last_lp([f["prompt"]])[0][nw]; self.set_full(None); return float(r)
            m = torch.zeros(1, T, device="cuda"); m[0, positions] = 1.0
            self._delta, self._mask = delta_t, m
            try:
                return float(self.last_lp([f["prompt"]])[0][nw])
            finally:
                self._delta, self._mask = None, None
        base = float(self.last_lp([f["prompt"]])[0][nw]); full = lp_with("full")
        gain = lambda v: (v - base) / (full - base) if abs(full - base) > 1e-9 else None
        lps = dict(last_subject=lp_with([subj[-1]]), all_subject=lp_with(subj), last_token=lp_with([last]))
        place = dict(base_lp_new=base, full_lp_new=full, **{f"lp_new_{k}": v for k, v in lps.items()},
                     **{f"share_{k}": gain(v) for k, v in lps.items()})
        U, S, Vt = torch.linalg.svd(delta_t.double(), full_matrices=False)
        u1 = U[:, 0]
        cos = lambda a, b: float((a.double() @ b.double()) / (torch.linalg.vector_norm(a.double()) * torch.linalg.vector_norm(b.double()) + 1e-30))
        keys = dict(cos_u1_k_last_subject=abs(cos(u1, h[subj[-1]])), cos_u1_k_last_token=abs(cos(u1, h[last])),
                    cos_u1_k_mean_subject=abs(cos(u1, h[subj].mean(0))))
        rows = np.flatnonzero((delta_np != 0).any(1))
        if 0 < len(rows) <= 50:
            keys["unit_activations"] = {int(r): dict(last_subject=float(h[subj[-1], r]), last_token=float(h[last, r])) for r in rows}
        return dict(tokens=[self.tok.decode([i]) for i in ids], subject_positions=subj, last_position=last,
                    subject_is_last=subj[-1] == last, output_change=out_change, place=place, keys=keys), S.cpu().numpy()

    def _mod(self, name):
        """tensor name -> (HF module, 'weight'|'bias', kind) with kind 'conv' (y = x W + b) or 'ln'."""
        parts = name.split("."); obj = self.model.transformer
        for q in parts[:-1]:
            obj = obj[int(q)] if q.isdigit() else getattr(obj, q)
        return obj, parts[-1], ("ln" if isinstance(obj, torch.nn.LayerNorm) else "conv")

    def set_edit(self, edit_t):
        """Apply {name: delta tensor} to the weights; None restores all."""
        if not hasattr(self, "_orig"):
            self._orig = {}
        for k, v in self._orig.items():
            m, w, _ = self._mod(k); getattr(m, w).data = v
        if edit_t:
            for k, d in edit_t.items():
                m, w, _ = self._mod(k); P = getattr(m, w)
                self._orig.setdefault(k, P.data.clone()); P.data = self._orig[k] + d

    def _extra(self, mod, kind, x, dW, db):
        if kind == "conv":
            e = x.new_zeros(x.shape[:-1] + ((dW.shape[1] if dW is not None else db.shape[0]),))
            if dW is not None:
                e = e + x @ dW
            if db is not None:
                e = e + db
            return e
        xn = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + mod.eps)
        return torch.zeros_like(xn) + (xn * dW if dW is not None else 0) + (db if db is not None else 0)

    def _by_module(self, edit_t):
        mods = {}
        for k, d in edit_t.items():
            m, w, kind = self._mod(k)
            r = mods.setdefault(".".join(k.split(".")[:-1]), dict(mod=m, kind=kind, dW=None, db=None))
            r["dW" if w == "weight" else "db"] = d
        return mods

    @torch.no_grad()
    def place_open(self, f, edit_t):
        """Deltas act only at the given positions: share of the full-edit gain in log p(new), output change per module."""
        ids, subj = self.subject_positions(f["prompt"], f["subject"]); T = len(ids); last = T - 1; nw = f["new_id"]
        mods = self._by_module(edit_t); state = dict(mask=None, cap=None)
        def mk(name, r):
            def hook(mod, inp, out):
                x = inp[0]
                if state["cap"] is not None:
                    state["cap"][name] = self._extra(mod, r["kind"], x, r["dW"], r["db"])[0].detach()
                if state["mask"] is not None:
                    return out + self._extra(mod, r["kind"], x, r["dW"], r["db"]) * state["mask"][..., None]
                return out
            return hook
        hs = [r["mod"].register_forward_hook(mk(n_, r)) for n_, r in mods.items()]
        try:
            state["cap"] = {}; self.last_lp([f["prompt"]]); cap = state["cap"]; state["cap"] = None
            nrm = lambda v: float(torch.linalg.vector_norm(v.double()))
            out_change = {n_: dict(last_subject=nrm(c[subj[-1]]), all_subject=nrm(c[subj]), last_token=nrm(c[last])) for n_, c in cap.items()}
            base = float(self.last_lp([f["prompt"]])[0][nw])
            def lp_mask(positions):
                m = torch.zeros(1, T, device="cuda"); m[0, positions] = 1.0; state["mask"] = m
                try:
                    return float(self.last_lp([f["prompt"]])[0][nw])
                finally:
                    state["mask"] = None
            lps = dict(last_subject=lp_mask([subj[-1]]), all_subject=lp_mask(subj), last_token=lp_mask([last]))
        finally:
            for h in hs:
                h.remove()
        self.set_edit(edit_t); full = float(self.last_lp([f["prompt"]])[0][nw]); self.set_edit(None)
        gain = lambda v: (v - base) / (full - base) if abs(full - base) > 1e-9 else None
        place = dict(base_lp_new=base, full_lp_new=full, **{f"lp_new_{k}": v for k, v in lps.items()},
                     **{f"share_{k}": gain(v) for k, v in lps.items()})
        return dict(tokens=[self.tok.decode([i]) for i in ids], subject_positions=subj, last_position=last,
                    subject_is_last=subj[-1] == last, output_change_per_module=out_change, place=place)

    def behaviour_open(self, f, edit_t):
        self.set_full = lambda d: self.set_edit(d)          # behaviour() calls set_full
        try:
            return Evaluator.behaviour(self, f, edit_t)
        finally:
            del self.set_full

    def measure(self, n, delta_np=None, mode="fixed"):
        """All measures of fact n; delta_np: None, an array for EDIT_TENSOR, or {tensor: delta} (multi-tensor path)."""
        f = self.facts[n]
        if isinstance(delta_np, dict) and (mode == "open" or set(delta_np) != {EDIT_TENSOR}):
            edit_t = {k: torch.from_numpy(v).cuda() for k, v in delta_np.items()}
            beh = self.behaviour_open(f, edit_t)
            return dict(behaviour=beh, structure=structure_multi(delta_np, self.shapes), **self.place_open(f, edit_t))
        if isinstance(delta_np, dict):
            delta_np = delta_np[EDIT_TENSOR]
        if delta_np is None:
            return dict(behaviour=self.behaviour(f, None))
        d = torch.from_numpy(delta_np).cuda()
        beh = self.behaviour(f, d)
        pl, sv = self.place(f, d, delta_np)
        return dict(behaviour=beh, structure=structure(delta_np, sv), **pl)
