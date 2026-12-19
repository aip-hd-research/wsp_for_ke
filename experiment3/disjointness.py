"""Overlap of the methods' training contexts (AND reader prompt sets, Writer negatives) with the test prompts (CPU).
Usage: python disjointness.py {negatives,wild} --ds cf --out neg_cf.json"""
import argparse, json, os, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ke import config as C, data as D, evaluate as E  # noqa: E402
from ke.and_reader import WriterAND  # noqa: E402
from ke.writer import MENTIONS, Writer  # noqa: E402

BARE = ["{}", "{}"]


def grams(t, s, n=3):
    w = re.findall(r"\w+", t.replace(s, " ").lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def tmpl_match(prompt, templates):
    for t in templates:
        a, b = t.split("{}")
        if prompt.startswith(a) and prompt.endswith(b) and len(prompt) > len(a) + len(b):
            return t, prompt[len(a):len(prompt) - len(b) if b else None]
    return None, None


def builders(tok, ds):
    f = WriterAND.__new__(WriterAND); f.t = tok; f.ds = ds; f.hp = dict(C.AND_READER)
    c = Writer.__new__(Writer); c.t = tok; c.ds = ds; c.hp = dict(C.WRITER); c.disjoint = False
    return f, c


def negatives(a, tok, recs):
    f, c = builders(tok, a.ds)
    sp = D.splits(); tm_m, tm_e = sp["templates_method"], sp["templates_eval"]
    inter = {r: set(tm_m.get(r, [])) & set(tm_e.get(r, [])) for r in tm_e}
    agg = dict(n=0, nb_tmpl_in_N4=0, nb=0, nb_subj_in_N4=0, ment_sent_exact=0, g3_mention=[], g3_otherrel=[], or_tmpl_in_N2=0, or_n=0)
    for rec in recs:
        rr = rec["requested_rewrite"]; s = rr["subject"]
        sets = f._sets(rec, BARE); wn = c.negatives(rec)
        P_ = D.pool(a.ds); cand_t = {rr["prompt"]} | set(f._rel_templates(rec)) | set(P_["tm"].get(rr.get("relation_id"), []))
        cand_t |= {t for r in P_["tm"] for t in P_["tm"][r]}
        neg_ps = sets["othersubj"] + [p.split(". ")[-1] for p in sets["mention"] + sets["stmt"]] \
            + [(b_.split(". ")[-1] if ". " in b_ else b_.strip()) for a_, b_ in wn.get("mention", []) + wn.get("stmt", [])]
        tmpls = sorted({t for t in cand_t if t.count("{}") == 1 and any(tmpl_match(q, [t])[0] for q in neg_ps)}, key=len, reverse=True)
        n4 = sets["mention"] + sets["stmt"] + [a_ + s + b_ for a_, b_ in wn.get("mention", []) + wn.get("stmt", [])]
        n4_subj = set()
        for p in sets["mention"] + sets["stmt"]:
            for t in tmpls:
                _, o = tmpl_match(p.split(". ")[-1] if ". " in p else p, [t])
                if o:
                    n4_subj.add(o.strip())
        n2 = sets["otherrel"] + [a_ + s + b_ for a_, b_ in wn.get("otherrel", [])]
        nbp = [x if isinstance(x, str) else x["prompt"] for x in rec["neighborhood_prompts"]]
        if a.ds == "zsre":
            nbp = nbp[:1]
        test_ment = [f"{E.MENTION_NEUTRAL.format(s)} {p}" for p in nbp] + [f"{rr['prompt'].format(s)} {rr['target_new']['str']}. {p}" for p in nbp]
        agg["ment_sent_exact"] += int(E.MENTION_NEUTRAL in MENTIONS)
        g_tr = set().union(*[grams(p, s) for p in n4]) if n4 else set()
        for p in test_ment:
            g = grams(p, s); agg["g3_mention"].append(len(g & g_tr) / max(1, len(g)))
        for p in nbp:
            agg["nb"] += 1
            t, o = tmpl_match(p, tmpls)
            agg["nb_tmpl_in_N4"] += int(t is not None)
            agg["nb_subj_in_N4"] += int(o is not None and o.strip() in n4_subj)
        n2set = set(n2); g2 = set().union(*[grams(p, s) for p in n2]) if n2 else set()
        for p in E.otherrel_prompts(rec, a.ds):
            agg["or_n"] += 1; agg["or_tmpl_in_N2"] += int(p in n2set)
            g = grams(p, s); agg["g3_otherrel"].append(len(g & g2) / max(1, len(g)))
        agg["n"] += 1
    mean = lambda x: round(sum(x) / max(1, len(x)), 4)
    return dict(ds=a.ds, split=a.split, n_records=agg["n"],
                template_split_overlap_method_vs_eval=sum(len(v) for v in inter.values()),
                mention_sentence_eval_in_training_list=agg["ment_sent_exact"],
                neighbour_prompts=agg["nb"], neighbour_template_in_N4_templates=agg["nb_tmpl_in_N4"],
                neighbour_subject_in_N4_subjects=agg["nb_subj_in_N4"],
                mention_test_3gram_share_in_N4=mean(agg["g3_mention"]),
                otherrel_test_prompts=agg["or_n"], otherrel_test_prompt_in_N2=agg["or_tmpl_in_N2"],
                otherrel_test_3gram_share_in_N2=mean(agg["g3_otherrel"]))


def wild(a, tok, recs):
    f, c = builders(tok, a.ds)
    if a.ds == "zsre":
        raw = D.raw("zsre")
        get = lambda r: ((raw[r["case_id"]] or {}).get("rephrase"), (raw[r["case_id"]] or {}).get("loc"))
    else:
        Wd = {r["case_id"]: r for r in json.load(open(os.path.join(C.WILD, "data", "counterfact-edit.json")))}

        def get(r):
            w = Wd.get(r["case_id"]); rr = r["requested_rewrite"]
            ok = w is not None and w["subject"] == rr["subject"] and w["target_new"] == rr["target_new"]["str"]
            return (w["rephrase_prompt"], w["locality_prompt"]) if ok else (None, None)
    agg = dict(n=0, reph_exact_in_P=0, reph_exact_in_N=0, reph_tmpl_in_P=0, reph_tmpl_in_N=0, reph_g3_P=[], reph_g3_N=[], reph_g3_edit=[],
               exact_cases=[], loc_exact_in_train=0, loc_subj_is_edit_subj=0, n_loc=0)
    strip = lambda p: p.split(". ")[-1].strip() if ". " in p else p.strip()
    for rec in recs:
        reph, loc = get(rec)
        if not reph:
            continue
        rr = rec["requested_rewrite"]; s = rr["subject"]; agg["n"] += 1
        S = f._sets(rec, BARE); wn = c.negatives(rec)
        P = [strip(p) for p in S["pos"]] + [t.format(s) for t in c.rel_templates(rec)]
        N = [strip(p) for k in ("otherrel", "othersubj", "mention", "stmt", "essence") for p in S.get(k, [])] \
            + [strip(x + s + y) for k in wn for x, y in wn[k]]
        tP = {p.replace(s, "{}") for p in P}; tN = {p.replace(s, "{}") for p in N}
        r0 = reph.strip()
        agg["reph_exact_in_P"] += int(r0 in set(P)); agg["reph_exact_in_N"] += int(r0 in set(N))
        agg["reph_tmpl_in_P"] += int(s in r0 and r0.replace(s, "{}") in tP); agg["reph_tmpl_in_N"] += int(s in r0 and r0.replace(s, "{}") in tN)
        g = grams(r0, s)
        gP = set().union(*[grams(p, s) for p in P]) if P else set(); gN = set().union(*[grams(p, s) for p in N]) if N else set()
        agg["reph_g3_P"].append(len(g & gP) / max(1, len(g))); agg["reph_g3_N"].append(len(g & gN) / max(1, len(g)))
        agg["reph_g3_edit"].append(len(g & grams(rr["prompt"].format(s), s)) / max(1, len(g)))
        if r0 in set(P) or r0 in set(N):
            agg["exact_cases"].append(dict(case_id=rec["case_id"], rephrase=r0, inP=r0 in set(P), inN=r0 in set(N)))
        if loc:
            agg["n_loc"] += 1; agg["loc_exact_in_train"] += int(loc.strip() in set(P) | set(N)); agg["loc_subj_is_edit_subj"] += int(s in loc)
    mean = lambda x: round(sum(x) / max(1, len(x)), 4)
    res = {k: (mean(v) if isinstance(v, list) and k != "exact_cases" else v) for k, v in agg.items()}
    res.update(ds=a.ds, split=a.split, start=a.start)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("check", choices=["negatives", "wild"])
    ap.add_argument("--ds", required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--ids", default=None, help="comma-separated case_ids of --split"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.MODEL); tok.pad_token = tok.eos_token
    recs = D.load(a.ds, a.split, tok)
    if a.ids:
        by_id = {r["case_id"]: r for r in recs}; recs = [by_id[int(i)] for i in a.ids.split(",")]
    else:
        recs = recs[a.start:a.start + a.n]
    res = (negatives if a.check == "negatives" else wild)(a, tok, recs)
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
