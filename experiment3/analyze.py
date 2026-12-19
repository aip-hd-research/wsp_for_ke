"""Statistics of the final evaluation: bootstrap cells, Holm-corrected paired tests and MDE (Tables 3 and 10, App. D.3).
Usage: python analyze.py --results results --out results/final_analysis"""
import argparse, collections, json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ke import config as C, data as D  # noqa: E402

B, SEED = C.BOOTSTRAP["B"], C.BOOTSTRAP["seed"]
ROWS = [  # label, file prefix
    ("Writer (L13)", "Writer"), ("Writer, disjoint contexts (L13)", "WriterD"), ("Writer + AND (L47)", "WriterAND"),
    ("ROME (L13)", "ROMEL13"), ("ROME-LTI-fix (L13)", "ROMELTIfixL13"), ("ROME-LTI (L13, as released)", "ROMELTIL13"),
    ("ROME (L17)", "ROME"), ("ROME-LTI (L17, as released)", "ROMELTI"), ("AlphaEdit (L13-17)", "AlphaEdit"),
    ("MEMIT (L13-17)", "MEMIT"), ("RETS (L35)", "RETS"), ("Writer (L17)", "WriterL17"),
]
WILD_KEYS = ["WILD", "WILD_rewrite", "WILD_rephrase", "WILD_loc", "ES", "PS", "NS", "MNS_neutral", "MNS_stmt", "KL_otherrel",
             "KL_essence", "s_edit"]
RIP_KEYS = ["edit_success", "RS_paper", "dlogp_gold", "kl", "top1_kept"]
MAIN_KEYS = ["WILD", "WILD_rewrite", "WILD_rephrase", "ES", "PS", "NS", "MNS_neutral", "MNS_stmt", "KL_otherrel"]
W, WD, AND, RL, LF, RE = "Writer (L13)", "Writer, disjoint contexts (L13)", "Writer + AND (L47)", "ROME (L13)", "ROME-LTI-fix (L13)", "RETS (L35)"
FAMS = [("P1 Writer vs baselines", [(W, RL), (W, LF), (W, RE)], True), ("P2 AND vs Writer", [(AND, W)], True),
        ("P3 Writer disjoint vs Writer", [(WD, W)], True),
        ("P4 Writer L17 vs ROME (L17), ROME-LTI (L17), Writer (L13)",
         [("Writer (L17)", "ROME (L17)"), ("Writer (L17)", "ROME-LTI (L17, as released)"), ("Writer (L17)", W)], True),
        ("descriptive", [(W, "ROME-LTI (L13, as released)"), (W, "AlphaEdit (L13-17)"), (W, "MEMIT (L13-17)"),
                         (LF, RL), (RL, "ROME (L17)")], False)]
SUBSETS = ("all", "without_pool_subject", "without_replacements")


def load(f):
    return {r["case_id"]: r for r in map(json.loads, open(f)) if "skipped" not in r} if os.path.exists(f) else None


def wild_ep(r):
    w, m = r["wild"], r["metrics"]
    rw, rp = w.get("rewrite_acc"), w.get("rephrase_acc")
    if not w.get("rephrase_prompt"):          # CF fact without WILD material
        rw = rp = None
    acc = [float(x) for x in (rw, rp) if x is not None]
    g = lambda k: float(m[k]) if m.get(k) is not None else np.nan
    return dict(WILD=np.mean(acc) if acc else np.nan, WILD_rewrite=np.nan if rw is None else float(rw),
                WILD_rephrase=np.nan if rp is None else float(rp),
                WILD_loc=np.nan if w.get("locality_acc") is None else float(w["locality_acc"]),
                ES=g("ES"), PS=g("PS"), NS=g("NS"), MNS_neutral=g("MNS_neutral"), MNS_stmt=g("MNS_stmt"),
                KL_otherrel=g("KL_otherrel"), KL_essence=g("KL_essence"), s_edit=float(r.get("t_edit", np.nan)))


def rip_ep(r):
    d = {"edit_success": float(bool(r["edit_success"]))}
    d["RS_paper"] = float(r["rs"]) if (r["edit_success"] and r["rs"] is not None) else np.nan
    for k in ("dlogp_gold", "kl", "top1_kept"):
        v = r.get(k) or []
        d[k] = float(np.mean(v)) if v else np.nan
    return d


def cell(x, idx):
    x = np.asarray(x, float); ok = ~np.isnan(x)
    if ok.sum() == 0:
        return dict(m=None, lo=None, hi=None, n=0)
    with np.errstate(all="ignore"):
        bs = np.nanmean(x[idx], 1)
    return dict(m=float(np.nanmean(x)), lo=float(np.nanpercentile(bs, 2.5)), hi=float(np.nanpercentile(bs, 97.5)), n=int(ok.sum()))


def test(d, idx):
    c = cell(d, idx)
    if c["n"] == 0:
        return dict(c, p=None, sd=None, mde=None)
    with np.errstate(all="ignore"):
        bs = np.nanmean(np.asarray(d, float)[idx], 1)
    bs = bs[~np.isnan(bs)]
    c["p"] = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    c["sd"] = float(bs.std()); c["mde"] = C.MDE_FACTOR * c["sd"]
    return c


def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); out = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); out[i] = run
    return out


def subjects():
    sp = D.splits()
    subj = {"cf": lambda i: D.raw("cf")[i]["requested_rewrite"]["subject"], "zsre": lambda i: D.raw("zsre")[i]["subject"]}
    pool_c = {ds: collections.Counter(subj[ds](i) for i in sp[ds]["pool"]) for ds in ("cf", "zsre")}
    pool_ids = {ds: set(sp[ds]["pool"]) for ds in ("cf", "zsre")}
    in_pool = {ds: (lambda i, ds=ds: pool_c[ds][subj[ds](i)] - (i in pool_ids[ds]) > 0) for ds in ("cf", "zsre")}
    return subj, in_pool, sp


def analyse(V, sel, keys):
    sel = np.asarray(sel, int)
    idx = np.random.default_rng(SEED).integers(0, len(sel), (B, len(sel)))
    Vs = {lab: {k: V[lab][k][sel] for k in keys} for lab in V}
    return Vs, idx, {lab: {k: cell(Vs[lab][k], idx) for k in keys} for lab in Vs}


def fmt(c, nd):
    return "-" if c is None or c.get("m") is None else f"{c['m']:.{nd}f}"


def tables(res):
    c = {ds: res["datasets"][ds]["subsets"]["all"]["cells"] for ds in res["datasets"]}
    L = ["Table 3: WILD zsRE | WILD CF | KL zsRE | KL CF | CF+ | Ripple (top-1 kept)"]
    for name, lab in (("ROME", RL), ("AlphaEdit", "AlphaEdit (L13-17)"), ("ROME-LTI", LF), ("RETS", RE), ("Writer", W), ("+ AND", AND)):
        L.append(f"{name:10s} " + " ".join([fmt(c["zsre"][lab]["WILD"], 2), fmt(c["cf"][lab]["WILD"], 2),
                                            fmt(c["zsre"][lab]["KL_otherrel"], 2), fmt(c["cf"][lab]["KL_otherrel"], 2),
                                            fmt(c["cf"][lab]["MNS_stmt"], 2), fmt(c["ripple"][lab]["top1_kept"], 2)]))
    L += ["", "Table 10: WILD | ES | PS | NS | KL | Mention | CF+ | s/edit"]
    rows10 = (("ROME", RL), ("ROME (L17)", "ROME (L17)"), ("AlphaEdit", "AlphaEdit (L13-17)"), ("MEMIT", "MEMIT (L13-17)"),
              ("ROME-LTI", LF), ("RETS", RE), ("Writer", W), ("+ AND", AND), ("Writer (L17)", "Writer (L17)"),
              ("Writer, disjoint", WD), ("ROME-LTI (L13, released)", "ROME-LTI (L13, as released)"),
              ("ROME-LTI (L17, released)", "ROME-LTI (L17, as released)"))
    for ds in ("zsre", "cf"):
        for name, lab in rows10:
            x = c[ds][lab]
            vals = [fmt(x["WILD"], 2), fmt(x["ES"], 2), fmt(x["PS"], 2)]
            vals += [fmt(x["NS"], 2), fmt(x["KL_otherrel"], 2), fmt(x["MNS_neutral"], 2), fmt(x["MNS_stmt"], 2)] if ds == "cf" else \
                ["--", fmt(x["KL_otherrel"], 2), "--", "--"]
            L.append(f"{ds:5s} {name:26s} " + " ".join(vals + [fmt(x["s_edit"], 1)]))
    L += ["", "Paired tests (all facts): family | A - B | dataset | d [95 %] | p | p_Holm | MDE"]
    for f in res["families"]["all"]:
        for t in f["tests"]:
            if t.get("m") is None:
                continue
            L.append(f"{f['family']} | {t['a']} - {t['b']} | {t['ds']} | {t['m']:.3f} [{t['lo']:.3f}, {t['hi']:.3f}] | "
                     f"{t['p']:.4f} | {('%.4f' % t['p_holm']) if 'p_holm' in t else '-'} | {t['mde']:.3f}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    subj, in_pool, sp = subjects()
    res = dict(bootstrap=dict(B=B, seed=SEED, shared_index_matrix_per_dataset_and_subset=True),
               rep5=C.ZSRE_REPLACEMENT_FACTS, datasets={}, families={})
    data = {}
    for ds in ("zsre", "cf", "ripple"):
        runs = {}
        for lab, p in ROWS:
            f = os.path.join(a.results, "final_ripple", f"{p}_popular.jsonl") if ds == "ripple" else \
                os.path.join(a.results, "final", f"{p}_{ds}.judged.jsonl")
            d = load(f)
            if d is not None:
                runs[lab] = d
        ids = sorted(set.intersection(*[set(v) for v in runs.values()]))
        keys = RIP_KEYS if ds == "ripple" else WILD_KEYS
        ep = rip_ep if ds == "ripple" else wild_ep
        V = {lab: {k: np.array([ep(runs[lab][i])[k] for i in ids], float) for k in keys} for lab in runs}
        subsets = {"all": np.arange(len(ids))}
        info = dict(n_shared=len(ids), n_per_row={lab: len(v) for lab, v in runs.items()},
                    missing=[lab for lab, _ in ROWS if lab not in runs])
        if ds != "ripple":
            ov = [j for j, i in enumerate(ids) if in_pool[ds](i)]
            subsets["without_pool_subject"] = [j for j in range(len(ids)) if j not in set(ov)]
            info["n_pool_subject_overlap"] = len(ov); info["n_pool_subject_overlap_testsplit"] = sum(in_pool[ds](i) for i in sp[ds]["test"])
            info["unique_test_subjects"] = len({subj[ds](i) for i in sp[ds]["test"]})
            info["unique_test_subjects_in_pool"] = sum(in_pool[ds](i) for i in {subj[ds](i): i for i in sp[ds]["test"]}.values())
            info["n_wild"] = int((~np.isnan(V[W]["WILD"])).sum())
            if ds == "zsre":
                subsets["without_replacements"] = [j for j, i in enumerate(ids) if i not in C.ZSRE_REPLACEMENT_FACTS]
                info["rep5_present"] = [i for i in C.ZSRE_REPLACEMENT_FACTS if i in set(ids)]
                info["rep5_subject_in_other_pool_record"] = [i for i in C.ZSRE_REPLACEMENT_FACTS if in_pool[ds](i)]
                info["skipped_empty_alt"] = sorted(set(sp["zsre"]["test"]) - set(ids))
        res["datasets"][ds] = dict(info=info, subsets={})
        for sname, sel in subsets.items():
            Vs, idx, cells = analyse(V, sel, keys)
            res["datasets"][ds]["subsets"][sname] = dict(n=len(sel), cells=cells if sname == "all" else
                                                         {lab: {k: cells[lab][k] for k in keys if k in MAIN_KEYS + RIP_KEYS} for lab in cells})
            data[(ds, sname)] = (Vs, idx, keys)
    for fam, pairs, corr in FAMS:
        for sname in SUBSETS:
            for k in WILD_KEYS + RIP_KEYS:
                if sname != "all" and k not in MAIN_KEYS + RIP_KEYS:
                    continue
                tests = []
                for ds in ("zsre", "cf", "ripple"):
                    if (ds, sname) not in data or k not in data[(ds, sname)][2]:
                        continue
                    Vs, idx, keys = data[(ds, sname)]
                    for x, y in pairs:
                        if x in Vs and y in Vs:
                            t = test(Vs[x][k] - Vs[y][k], idx); t.update(a=x, b=y, ds=ds); tests.append(t)
                if not tests:
                    continue
                if corr:
                    valid = [t for t in tests if t["p"] is not None]
                    for t, q in zip(valid, holm([t["p"] for t in valid])):
                        t["p_holm"] = q
                res["families"].setdefault(sname, []).append(dict(family=f"{fam} | {k}", endpoint=k, holm=corr,
                                                                  primary=(k == "WILD" and corr), tests=tests))
    json.dump(res, open(os.path.join(a.out, "final_cells.json"), "w"), indent=1)
    open(os.path.join(a.out, "tables.txt"), "w").write(tables(res))
    print(tables(res))


if __name__ == "__main__":
    main()
