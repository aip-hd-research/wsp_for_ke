"""Table 1, Figure 2 and the Appendix B numbers of Experiment 1 from the score files.
    python experiment1/tables.py --scores haiku=<OUT>/scores_haiku.json sonnet=... opus=... fable=... --tp0 <OUT>/baselines_tp0_ft.json --plus <OUT>/baselines_plus.json --out <OUT>"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
from wsp.stats import boot_ci, paired, mcnemar

ITEMS = list(range(1, 31))
TIERS = [("haiku", "Haiku 5.5"), ("sonnet", "Sonnet 5.5"), ("opus", "Opus 5.5"), ("fable", "Fable 5.2")]
CLASSES = [("dense_low_rank", "dense\nrank-1/\nlow-rank", "dense rank-1 / low-rank"),
           ("value_rewrite", "output-\ncolumn\nrewrite", "rewrite of an output column"),
           ("multi_layer_value", "value\ncolumns,\n≥2 layers", "value columns, several layers"),
           ("gated_neuron", "gated\nneuron", "gated neuron"),
           ("multi_layer_circuit", "circuit", "circuit across layers")]
DENSE = ("dense_low_rank", "value_rewrite", "multi_layer_value")      # Table 1: dense / neuron / circuit
NEURON, CIRCUIT = ("gated_neuron",), ("multi_layer_circuit",)
BASE = [("rome_L5", "ROME\nlayer 5", "≈ dense\nrank-1"), ("ft", "ft", "≈ dense"), ("ft+", "ft+", "≈ dense"),
        ("template_0.9", "TP0\nτ = 0.9", "≈ gated\nneuron"), ("template_0.5", "TP0\nτ = 0.5", "≈ gated\nneuron"),
        ("template+_0.5", "TP0+\nτ = 0.5", "≈ gated\nneuron")]
METRICS = [("efficacy", "Efficacy ↑"), ("leak_output", "Leak ↓"), ("transfer", "Transfer ↑"), ("specificity", "Specificity ↑"),
           ("dppl", "ΔPPL ↓ (median)")]
COMPARE = [("gated_neuron", "template_0.9"), ("gated_neuron", "template_0.5"), ("gated_neuron", "template+_0.5"),
           ("dense_low_rank", "rome_L5"), ("dense_low_rank", "ft+"), ("dense_low_rank", "ft"),
           ("multi_layer_circuit", "template_0.9"), ("multi_layer_circuit", "rome_L5")]
THIN = 5


def transfer(m):
    return m["heldout_hits_base_ok"] / m["heldout_n_base_ok"] if m["heldout_n_base_ok"] else None


MEAS = {"efficacy": lambda m: float(m["eff_top1"]), "leak_output": lambda m: m["leak_output"], "transfer": transfer,
        "specificity": lambda m: m["spec_agree"], "dppl": lambda m: m["ppl_increase"]}


def edit_class(row):
    """Structural class of the final edit from the tensors and layers it changes (same rule for every tier)."""
    if not row.get("edit"):
        return "none"
    st = row["stats"]; pt = st.get("per_tensor") or {}; layers = st.get("layers") or []
    attn = any(".attention." in k for k in pt)
    neuron = any("dense_h_to_4h" in k for k in pt)
    if len(layers) > 1:
        return "multi_layer_circuit" if neuron or attn else "multi_layer_value"
    if attn:
        return "attention_edit"
    if neuron:
        return "gated_neuron"
    if all("dense_4h_to_h" in k for k in pt) and st["L0"] <= 1000:
        return "value_rewrite"      # output column(s) of existing neuron(s) overwritten, input side untouched
    if any("dense_4h_to_h.weight" in k for k in pt) and st["L0"] > 1000:
        return "dense_low_rank"
    if any("layernorm" in k for k in pt):
        return "layernorm_edit"
    return "other"


def stream_tokens(fdir):
    """Output tokens counted by the runner, for sessions ended by a limit (no result message)."""
    mp = os.path.join(fdir or "", "meta.json")
    return (json.load(open(mp)).get("token_budget") or {}).get("output_tokens_stream") if os.path.exists(mp) else None


def sessions(score_file):
    rows = {r["item"]: r for r in json.load(open(score_file))["rows"]}
    S = []
    for n in ITEMS:
        r = rows[n]; m = r.get("m") if r.get("edit") else None
        ab = r.get("ablation") or {}
        s = dict(item=n, outcome=r["outcome"], cost=r["cost"], edit=bool(r.get("edit")), cls=edit_class(r),
                 L0=r["stats"]["L0"] if r.get("edit") else None,
                 output_tokens=(r.get("transcript") or {}).get("output_tokens") or stream_tokens(r.get("dir")),
                 unit_in_use=(ab.get("a_significant") or ab.get("b_significant")) if ab.get("applicable") else None)
        for k, fn in MEAS.items():
            s[k] = fn(m) if m else (0.0 if k == "efficacy" else None)
        S.append(s)
    return S


def baselines(tp0, plus):
    ctl = json.load(open(tp0))["items"]; cpl = json.load(open(plus))["items"]
    get = {"template_0.9": lambda n: ctl[str(n)]["template"]["0.9"]["m"], "template_0.5": lambda n: ctl[str(n)]["template"]["0.5"]["m"],
           "ft": lambda n: ctl[str(n)]["ft"]["m"], "template+_0.5": lambda n: cpl[str(n)]["template+"]["0.5"]["m"],
           "ft+": lambda n: cpl[str(n)]["ft+"]["m"], "rome_L5": lambda n: cpl[str(n)]["rome"]["m"]}
    return {b: {k: [fn(g(n)) if g(n) else None for n in ITEMS] for k, fn in MEAS.items()} for b, g in get.items()}


def summary(vals):
    out = {k: boot_ci(vals[k]) for k in ("efficacy", "leak_output", "transfer", "specificity")}
    d = [x for x in vals["dppl"] if x is not None]
    out["n"] = len(vals["efficacy"])
    out["dppl_median"] = float(np.median(d)) if d else None
    out["dppl_gt_10pct"] = sum(x > 0.10 for x in d)
    return out


def table1(S):
    out = dict(per={}, compare={})
    for t, _ in TIERS:
        P = {k: boot_ci([s[k] for s in S[t]]) for k in MEAS}
        d = [s["dppl"] for s in S[t] if s["dppl"] is not None]
        P.update(dppl_median=float(np.median(d)), dppl_gt_10pct=sum(x > 0.10 for x in d),
                 classes={c: [s["cls"] for s in S[t]].count(c) for c in sorted({s["cls"] for s in S[t]})},
                 outcomes={o: [s["outcome"] for s in S[t]].count(o) for o in sorted({s["outcome"] for s in S[t]})})
        P["dense_neuron_circuit"] = [sum(P["classes"].get(c, 0) for c in g) for g in (DENSE, NEURON, CIRCUIT)]
        P["gated_neuron_unit_in_use"] = [sum(1 for s in S[t] if s["cls"] == "gated_neuron" and s["unit_in_use"]),
                                         sum(1 for s in S[t] if s["cls"] == "gated_neuron")]
        for k in ("output_tokens", "cost"):
            v = [s[k] for s in S[t] if s[k] is not None]
            P[k] = dict(median=float(np.median(v)), sum=float(np.sum(v)))
        out["per"][t] = P
    tiers = [t for t, _ in TIERS]
    for i, a in enumerate(tiers):
        for b in tiers[i + 1:]:
            va = {k: [s[k] for s in S[a]] for k in MEAS}; vb = {k: [s[k] for s in S[b]] for k in MEAS}
            out["compare"][f"{a}_vs_{b}"] = {k: (mcnemar([bool(x) for x in va[k]], [bool(x) for x in vb[k]]) if k == "efficacy" else paired(va[k], vb[k]))
                                             for k in MEAS}
    return out


def item_vector(sessions_, cls, k):
    v = []
    for n in ITEMS:
        x = [s[k] for s in sessions_ if s["item"] == n and s["cls"] == cls and s[k] is not None]
        v.append(float(np.mean(x)) if x else None)
    return v


def construction(S, B):
    """Figure 2 cells (per tier and construction, sessions with an edit) and paired comparisons with the baselines."""
    E = {t: [s for s in S[t] if s["edit"]] for t, _ in TIERS}
    pooled = [s for t, _ in TIERS for s in E[t]]
    out = dict(cells={}, pooled={}, baselines={b: summary(B[b]) for b, *_ in BASE}, paired={}, thin=[])
    for c, *_ in CLASSES:
        for t, _ in TIERS:
            ss = [s for s in E[t] if s["cls"] == c]
            if ss:
                out["cells"][f"{t}|{c}"] = summary({k: [s[k] for s in ss] for k in MEAS})
                if len(ss) < THIN:
                    out["thin"].append(f"{t}|{c}")
        out["pooled"][c] = summary({k: [s[k] for s in pooled if s["cls"] == c] for k in MEAS})
    out["pooled_dense_all"] = summary({k: [s[k] for s in pooled if s["cls"] in DENSE] for k in MEAS})
    for c, b in COMPARE:
        for t in [t for t, _ in TIERS] + ["pooled"]:
            src = pooled if t == "pooled" else E[t]
            res = {}
            for k in MEAS:
                a = item_vector(src, c, k); res[k] = paired(a, B[b][k])
                d = [x - y for x, y in zip(a, B[b][k]) if x is not None and y is not None]
                res[k]["median_diff"] = float(np.median(d)) if d else None
            if res["leak_output"]["n_pairs"]:
                out["paired"][f"{c}|{b}|{t}"] = res
    return out


def figure(R, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors as mcolors
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#666666", "xtick.color": "#333333", "ytick.color": "#333333"})
    cm1, cm2 = plt.get_cmap("viridis"), plt.get_cmap("magma_r")
    n1, n2 = mcolors.Normalize(0, 1), mcolors.Normalize(0, 0.10)
    panels = [("Baselines", [(b, f"{l}\n{cp}", R["baselines"][b]) for b, l, cp in BASE])]
    panels += [(lab, [(c, l, R["cells"].get(f"{t}|{c}")) for c, l, _ in CLASSES]) for t, lab in TIERS]
    fig = plt.figure(figsize=(16.2, 4.3))
    gs = fig.add_gridspec(1, 7, width_ratios=[6.8, 0.55, 5, 5, 5, 5, 0.9], wspace=0.07, left=0.075, right=0.955, top=0.9, bottom=0.27)
    axes = [fig.add_subplot(gs[0, 0])] + [fig.add_subplot(gs[0, i]) for i in range(2, 6)]
    for ax, (title, cols) in zip(axes, panels):
        nr, nc = len(METRICS), len(cols)
        ax.set_xlim(-0.5, nc - 0.5); ax.set_ylim(nr - 0.5, -0.5)
        for j, (key, lab, x) in enumerate(cols):
            for i, (k, _) in enumerate(METRICS):
                v = None if x is None else (x["dppl_median"] if k == "dppl" else x[k]["est"])
                col = "#d9d9d9" if v is None else (cm2(n2(min(max(v, 0), 0.10))) if k == "dppl" else cm1(n1(v)))
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=col, edgecolor="white", linewidth=1.5))
                if v is not None:
                    rgb = mcolors.to_rgb(col); lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                    ax.text(j, i, f"{100 * v:+.1f}%" if k == "dppl" else f"{v:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if lum < 0.5 else "#111111")
            n = 0 if x is None else x["n"]; thin = 0 < n < THIN
            ax.text(j, nr - 0.5 + 0.08, f"n = {n}{'†' if thin else ''}", ha="center", va="top", fontsize=7.5,
                    color="#b00020" if thin else "#444444", transform=ax.transData, clip_on=False)
        ax.set_xticks(range(nc)); ax.set_xticklabels([c[1] for c in cols], fontsize=7.5, linespacing=1.05)
        ax.tick_params(axis="x", length=0, pad=15); ax.xaxis.set_ticks_position("bottom")
        ax.set_yticks(range(len(METRICS))); ax.set_yticklabels([m[1] for m in METRICS] if ax is axes[0] else [])
        ax.tick_params(axis="y", length=0); ax.set_title(title, fontsize=10, weight="bold")
        ax.axhline(len(METRICS) - 1.5, color="#333333", lw=1.0)
        for s in ax.spines.values():
            s.set_visible(False)
    cax = fig.add_subplot(gs[0, 6]); cax.axis("off")
    c1 = cax.inset_axes([0.1, 0.27, 0.2, 0.73]); c2 = cax.inset_axes([0.1, 0.0, 0.2, 0.19])
    fig.colorbar(plt.cm.ScalarMappable(n1, cm1), cax=c1).set_label("Efficacy, leak,\ntransfer, specificity", fontsize=7.5)
    cb2 = fig.colorbar(plt.cm.ScalarMappable(n2, cm2), cax=c2, ticks=[0, 0.05, 0.10])
    cb2.ax.set_yticklabels(["0%", "5%", "≥10%"]); cb2.set_label("ΔPPL", fontsize=7.5)
    for c in (c1, c2):
        c.tick_params(labelsize=7)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig_quality_by_construction.{ext}"), dpi=220)
    plt.close(fig)


def fmt(x):
    return f"{x['est']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs=4, required=True, metavar="TIER=FILE")
    ap.add_argument("--tp0", required=True); ap.add_argument("--plus", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args()
    files = dict(x.split("=", 1) for x in a.scores)
    S = {t: sessions(files[t]) for t, _ in TIERS}
    T1 = table1(S); R = construction(S, baselines(a.tp0, a.plus))
    os.makedirs(a.out, exist_ok=True)
    json.dump(T1, open(os.path.join(a.out, "table1.json"), "w"), indent=1, default=float)
    json.dump(R, open(os.path.join(a.out, "construction_analysis.json"), "w"), indent=1, default=float)
    if not a.no_figure:
        figure(R, a.out)
    for t, lab in TIERS:
        P = T1["per"][t]; e = P["efficacy"]
        dnc = " / ".join(str(x) if x else "--" for x in P["dense_neuron_circuit"])
        print(f"{lab} & {round(e['est'] * 30)}/30 & {fmt(P['leak_output'])} & {fmt(P['transfer'])} & {P['specificity']['est']:.2f} & "
              f"{100 * P['dppl_median']:+.1f}% & {P['dppl_gt_10pct']} & {dnc} \\\\")


if __name__ == "__main__":
    main()
