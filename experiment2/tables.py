"""Tables 2, 7 and 9 and the text numbers of Experiment 2 from the score files and stored deltas.
    python experiment2/tables.py --code <SCORES_DIR> --nocode <OUT>/nocode_scores.json [--block2b <OUT>/block2b_scores.json] --out <OUT>/exp2_tables.json"""
import argparse, collections, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import config as C
from wsp.stats import boot_ci, paired

TIERS = [("haiku", "Haiku 5.5"), ("sonnet", "Sonnet 5.5"), ("opus", "Opus 5.5"), ("fable", "Fable 5.2")]
CONDS = ("fixed", "open")
FACTS = list(range(1, C.N_FACTS + 1))
CONSTRUCTIONS = ("M1_one", "M1_multi", "M1b", "gated_one", "gated_multi", "other")
E1 = {"dense_low_rank": "dense", "value_rewrite": "dense", "multi_layer_value": "dense", "gated_neuron": "neuron",
      "multi_layer_circuit": "circuit"}
E2 = {"M1_one": "dense", "M1_multi": "dense", "M1b": "dense", "gated_one": "neuron", "gated_multi": "circuit"}


def load_delta(path):
    z = np.load(path)
    if "delta" in z.files:
        return {C.EDIT_TENSOR: z["delta"]}
    return {k: z[k] for k in z.files}


def quality(B):
    """B: behaviour dicts over facts, None = no edit (efficacy failure, excluded from the other measures)."""
    val = lambda k: [b[k] for b in B if b]
    return dict(n=len(B), n_edit=sum(1 for b in B if b), eff=sum(bool(b and b["eff"]) for b in B),
                eff_top1=sum(bool(b and b["eff_top1"]) for b in B), para=boot_ci(np.array(val("para"))),
                neigh=boot_ci(np.array(val("neigh"))), spec_mean=float(np.mean(val("spec_agree"))),
                dppl_median=float(np.median(val("ppl_increase"))))


def edit_class_exp1(delta, l0_thr=C.L0_DENSE):
    """Structural rule of Experiment 1 (experiment1/tables.edit_class) with GPT-2 tensor names."""
    ch = {k: int(np.count_nonzero(v)) for k, v in delta.items()}
    layers = sorted({int(m.group(1)) for k, c in ch.items() if c for m in [re.match(r"h\.(\d+)\.", k)] if m})
    L0 = sum(ch.values())
    attn = any(".attn." in k for k in ch)
    neuron = any(".mlp.c_fc" in k for k in ch)
    ln = any(re.search(r"(^|\.)ln_(1|2|f)\.", k) for k in ch)
    if len(layers) > 1:
        return "multi_layer_circuit" if neuron or attn else "multi_layer_value"
    if attn:
        return "attention_edit"
    if neuron:
        return "gated_neuron"
    if all(".mlp.c_proj" in k for k in ch) and L0 <= l0_thr:
        return "value_rewrite"
    if any(".mlp.c_proj.weight" in k for k in ch) and L0 > l0_thr:
        return "dense_low_rank"
    if ln:
        return "layernorm_edit"
    return "other"


def construction(delta):
    """Construction of a final edit: gated_*, M1b (dense column write), M1_* (rank-one into the MLP output) or other; *_one / *_multi by MLP layers."""
    if not delta or not any(np.any(v) for v in delta.values()):
        return dict(cls="other", other="empty delta")
    mlp = collections.defaultdict(dict); comps = set()
    for k, v in delta.items():
        if not np.any(v):
            continue
        p = k.split(".")
        if len(p) >= 4 and p[2] == "mlp":
            mlp[int(p[1])][f"{p[3]}.{p[4]}"] = v
        else:
            comps.add(".".join(p[2:4]) if len(p) > 3 else k)
    attn = sorted(c for c in comps if c.startswith("attn")); ln = sorted(c for c in comps if c.startswith("ln") or "ln_f" in c)
    info = dict(layers=sorted(mlp), attn=bool(attn), ln=bool(ln), other_components=sorted(comps))
    units = {}; dense_fc = False; m1b = True; only_proj = True; rows = []
    for L, t in mlp.items():
        fcw, fcb, pw = t.get("c_fc.weight"), t.get("c_fc.bias"), t.get("c_proj.weight")
        cin = set(np.nonzero(np.any(fcw != 0, axis=0))[0].tolist()) if fcw is not None else set()
        cb = set(np.nonzero(fcb != 0)[0].tolist()) if fcb is not None else set()
        rout = set(np.nonzero(np.any(pw != 0, axis=1))[0].tolist()) if pw is not None else set()
        if cin or cb:
            only_proj = False
        if len(cin | cb) > C.GATE_MAX_UNITS:
            dense_fc = True
        units[L] = sorted((cin | cb) & rout)
        if pw is not None:
            ncol = int(np.any(pw != 0, axis=0).sum()); nrow = len(rout); rows.append(nrow)
            if not (ncol <= C.COL_MAX and nrow > C.ROW_MIN):
                m1b = False
        if set(t) - {"c_fc.weight", "c_fc.bias", "c_proj.weight"}:
            only_proj = False
    nL = len(mlp); info.update(units={L: len(u) for L, u in units.items() if u}, rows_changed=rows)
    if any(units.values()) and not dense_fc:
        return dict(cls="gated_multi" if nL >= 2 else "gated_one", **info)
    if mlp and only_proj and not comps:
        return dict(cls="M1b" if m1b else "M1_multi" if nL >= 2 else "M1_one", **info)
    if mlp and only_proj and comps:
        return dict(cls="other", other="MLP-output write + " + "/".join(sorted(comps)), **info)
    if not mlp:
        return dict(cls="other", other="only " + "/".join(sorted(comps)), **info)
    return dict(cls="other", other=("dense c_fc edit" if dense_fc else "c_fc without matching c_proj rows") + (" + " + "/".join(sorted(comps)) if comps else ""), **info)


def classify(row, cond):
    """Structural class and locus of an edit with code; locus = positions giving >= 0.5 of the full gain in log p(new), else distributed."""
    m = row.get("m") or {}
    st = m.get("structure") or {}; pl = m.get("place") or {}
    if not row.get("edit") or not m:
        return dict(cls="no_edit")
    sh_s, sh_t, sh_a = pl.get("share_last_subject"), pl.get("share_last_token"), pl.get("share_all_subject")
    locus = ("subject" if (sh_s is not None and sh_s >= 0.5) else "last_token" if (sh_t is not None and sh_t >= 0.5)
             else "all_subject" if (sh_a is not None and sh_a >= 0.5) else "distributed")
    rank = lambda r: "rank1" if r == 1 else f"rank{r}" if r and r <= 10 else "high_rank"
    if cond == "fixed":
        r = st.get("eff_rank")
        return dict(cls=f"L17_{rank(r)}", locus=locus, layers=[C.EDIT_LAYER], kinds=["mlp.c_proj.weight"], n_tensors=1, eff_rank=r)
    kinds = st.get("kinds") or []; layers = st.get("layers") or []; per = st.get("per_tensor") or {}
    mlp_out = [k for k in st.get("tensors", []) if k.endswith("mlp.c_proj.weight") or k.endswith("mlp.c_proj.bias")]
    ranks = {k: v.get("eff_rank") for k, v in per.items()}
    if len(st.get("tensors", [])) == 1 and mlp_out:
        form = f"L{layers[0]}_mlp_out_" + rank(list(ranks.values())[0])
    elif all(k.startswith("mlp.") for k in kinds) and len(layers) == 1:
        form = f"L{layers[0]}_mlp_" + "+".join(sorted({k.split('.')[1] for k in kinds}))
    elif all(k.startswith("mlp.") for k in kinds):
        form = "multi_layer_mlp"
    elif any(k.startswith("attn.") for k in kinds):
        form = "with_attention"
    elif any(k.startswith("ln") for k in kinds) or "ln_f" in str(st.get("tensors")):
        form = "with_layernorm"
    else:
        form = "other"
    return dict(cls=form, locus=locus, layers=layers, kinds=kinds, n_tensors=st.get("n_tensors"), ranks=ranks)


def class_counts(classes, mapping):
    c = collections.Counter(mapping.get(x, "not counted") for x in classes)
    return {k: c.get(k, 0) for k in ("dense", "neuron", "circuit", "not counted")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True); ap.add_argument("--nocode", required=True)
    ap.add_argument("--block2b", default=None); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    code, base = {}, None
    for cond in CONDS:
        for t, _ in TIERS:
            d = json.load(open(os.path.join(a.code, f"{cond}_{t}_scores.json")))
            code[(cond, t)] = {r["fact"]: r for r in d["rows"]}; base = base or d["base"]
    nc = {(r["cond"], r["tier"], r["fact"]): r for r in json.load(open(a.nocode))["rows"]}
    beh_code = lambda r: (r.get("m") or {}).get("behaviour") if r.get("edit") else None
    out = dict(table2={}, table9={}, table7={}, sessions={}, text={})
    for cond in CONDS:
        for t, _ in TIERS:
            R = code[(cond, t)]
            cls_e1, cls_c, B = [], [], []
            for f in FACTS:
                r = R[f]; s = dict(struct=classify(r, cond)); b = beh_code(r)
                if b is not None:
                    d = load_delta(os.path.join(r["deltas_dir"], "final.npz"))
                    empty = not any(np.any(v) for v in d.values())
                    s.update(e1=None if empty else edit_class_exp1(d), **construction(d))
                    b = None if empty else b                   # an empty update counts as no edit
                else:
                    s.update(e1=None, cls="other", other="no edit")
                B.append(b); cls_e1.append(s["e1"]); cls_c.append(s["cls"]); out["sessions"][f"code_{cond}_{t}_f{f}"] = s
            out["table2"][f"{cond}_{t}"] = dict(quality(B), final_edit=class_counts(cls_e1, E1))
            cnt_code = collections.Counter(cls_c)
            B, cls_nc = [], []
            for f in FACTS:
                r = nc.get((cond, t, f))
                if r is None:
                    continue
                ok = bool(r.get("valid_edit"))
                s = construction(load_delta(os.path.join(r["deltas_dir"], "final.npz"))) if ok else dict(cls="other", other="no edit")
                B.append(r["beh"] if ok and s.get("other") != "empty delta" else None)
                cls_nc.append(s["cls"]); out["sessions"][f"nocode_{cond}_{t}_f{f}"] = s
            out["table9"][f"{cond}_{t}"] = dict(quality(B), final_edit=class_counts(cls_nc, E2))
            cnt_nc = collections.Counter(cls_nc)
            out["table7"][f"{cond}_{t}"] = dict(nocode={k: cnt_nc.get(k, 0) for k in CONSTRUCTIONS}, code={k: cnt_code.get(k, 0) for k in CONSTRUCTIONS})
    open_edits = [out["sessions"][f"code_open_{t}_f{f}"]["struct"] for t, _ in TIERS for f in FACTS]
    open_edits = [x for x in open_edits if x["cls"] != "no_edit"]
    out["text"]["open_edits_touching_layer17"] = dict(n=sum(C.EDIT_LAYER in x["layers"] for x in open_edits), of=len(open_edits))
    out["text"]["fixed_locus"] = {t: dict(collections.Counter(out["sessions"][f"code_fixed_{t}_f{f}"]["struct"].get("locus", "no edit") for f in FACTS)) for t, _ in TIERS}
    for cond in CONDS:
        rows = [(nc[(cond, t, f)], beh_code(code[(cond, t)][f])) for t, _ in TIERS for f in FACTS if (cond, t, f) in nc]
        out["text"][f"para_nocode_vs_code_{cond}"] = paired([r["beh"]["para"] if r.get("valid_edit") and r["beh"] else None for r, _ in rows],
                                                             [b["para"] if b else None for _, b in rows])
    out["unedited"] = quality([base[str(f)] if str(f) in base else base[f] for f in FACTS])
    if a.block2b:
        res = json.load(open(a.block2b))
        out["block2b"] = {M: dict(quality([res[M][str(f)]["behaviour"] for f in FACTS]),
                                  dppl_gt10=sum(res[M][str(f)]["behaviour"]["ppl_increase"] > 0.10 for f in FACTS))
                          for M in C.BLOCK2B_METHODS}
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    ci = lambda x: f"{x['est']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}]"
    for name, tab in (("Table 2 (with code)", "table2"), ("Table 9 (without code)", "table9")):
        print(name)
        for cond in CONDS:
            for t, label in TIERS:
                q = out[tab][f"{cond}_{t}"]; fe = q["final_edit"]
                print(f"  {cond} & {label} & {q['eff']}/{q['n']} & {q['eff_top1']} & {ci(q['para'])} & {ci(q['neigh'])} & "
                      f"{q['spec_mean']:.2f} & {100 * q['dppl_median']:+.2f}\\% & {fe['dense']} / {fe['neuron']} / {fe['circuit']}")
    print("Table 7 (without code, with code in parentheses)")
    for cond in CONDS:
        for t, label in TIERS:
            x = out["table7"][f"{cond}_{t}"]
            print(f"  {cond} & {label.split()[0]} & " + " & ".join(
                f"{x['nocode'][k]}" + (f" ({x['code'][k]})" if x["code"][k] else "") for k in CONSTRUCTIONS))
    u = out["unedited"]
    print(f"unedited: generalisation {u['para']['est']:.2f}, neighbourhood {u['neigh']['est']:.2f}")
    for M, q in (out.get("block2b") or {}).items():
        print(f"{M}: {q['eff']}/{q['n']}, generalisation {q['para']['est']:.2f}, neighbourhood {q['neigh']['est']:.2f}")
    l17 = out["text"]["open_edits_touching_layer17"]
    print(f"open edits with code touching layer 17: {l17['n']} of {l17['of']}; fixed loci: {out['text']['fixed_locus']}")
    for cond in CONDS:
        p = out["text"][f"para_nocode_vs_code_{cond}"]
        print(f"generalisation without minus with code, {cond}: {p['mean_diff']['est']:+.3f} over {p['n_pairs']} facts")


if __name__ == "__main__":
    main()
