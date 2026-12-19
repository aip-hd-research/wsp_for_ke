"""CounterFact and zsRE records, the dev / test / pool splits and the method-side pool resources."""
import collections, json, os, random
from . import config as C

_RAW, _POOL, _ZT = {}, {}, None


def raw(ds):
    if ds not in _RAW:
        _RAW[ds] = json.load(open(os.path.join(C.DATA_DIR, "counterfact.json" if ds == "cf" else "zsre_mend_eval.json")))
    return _RAW[ds]


def make_splits(exp2_subjects):
    out = {}
    cf = raw("cf"); rng = random.Random(C.SPLIT_SEED)
    idx = [i for i, r in enumerate(cf) if r["requested_rewrite"]["subject"] not in exp2_subjects]; rng.shuffle(idx)
    out["cf"] = dict(dev=idx[:C.N_DEV], test=idx[C.N_DEV:C.N_DEV + C.N_TEST], pool=sorted(idx[C.N_DEV + C.N_TEST:]))
    zs = raw("zsre"); rng = random.Random(C.SPLIT_SEED + 1)
    idx = [i for i, r in enumerate(zs) if r["subject"] in r["src"] and r["subject"] not in exp2_subjects]; rng.shuffle(idx)
    out["zsre"] = dict(dev=idx[:C.N_DEV], test=idx[C.N_DEV:C.N_DEV + C.N_TEST], pool=sorted(idx[C.N_DEV + C.N_TEST:]))
    by_rel = {}
    for r in cf:
        rr = r["requested_rewrite"]; by_rel.setdefault(rr["relation_id"], set()).add(rr["prompt"])
    rng = random.Random(C.SPLIT_SEED + 2); tm, te = {}, {}
    for rel in sorted(by_rel):
        ts = sorted(by_rel[rel]); rng.shuffle(ts)
        if len(ts) == 1:
            (te if rng.random() < 0.5 else tm)[rel] = ts
        else:
            h = len(ts) // 2; tm[rel] = ts[:h]; te[rel] = ts[h:]
    out["templates_method"] = tm; out["templates_eval"] = te
    return out


_SPLITS = None


def splits():
    global _SPLITS
    if _SPLITS is None:
        _SPLITS = json.load(open(C.SPLITS))
    return _SPLITS


def zsre_record(r, i, tok):
    ans = tok(" " + r["loc_ans"])["input_ids"]
    return {"case_id": i, "requested_rewrite": {"prompt": r["src"].replace(r["subject"], "{}"), "subject": r["subject"],
            "target_new": {"str": r["answers"][0]}, "target_true": {"str": "<|endoftext|>"}},
            "paraphrase_prompts": [r["rephrase"]],
            "neighborhood_prompts": [{"prompt": r["loc"] + "?" + tok.decode(ans[:k]), "target": tok.decode(ans[k])} for k in range(len(ans))],
            "loc": r["loc"], "loc_ans": r["loc_ans"], "attribute_prompts": [], "generation_prompts": []}


def load(ds, split, tok=None):
    s = splits()[ds][split]; R = raw(ds)
    if ds == "cf":
        return [R[i] for i in s]
    return [zsre_record(R[i], i, tok) for i in s]


def pool(ds):
    """Subjects by relation (CF) or all pool subjects (zsRE), and the method half of the relation templates."""
    if ds not in _POOL:
        sp = splits(); R = raw(ds)
        if ds == "cf":
            by_rel = {}
            for i in sp["cf"]["pool"]:
                rr = R[i]["requested_rewrite"]; by_rel.setdefault(rr["relation_id"], []).append(rr["subject"])
            subj_all = sorted({s for v in by_rel.values() for s in v})
        else:
            by_rel = {}; subj_all = sorted({R[i]["subject"] for i in sp["zsre"]["pool"]})
        _POOL[ds] = dict(by_rel=by_rel, subj=subj_all, tm=sp["templates_method"])
    return _POOL[ds]


def zsre_rephrase_templates():
    """zsRE question template -> its rephrase templates, mined from pool records only."""
    global _ZT
    if _ZT is None:
        R = raw("zsre"); tm = collections.defaultdict(set)
        for i in splits()["zsre"]["pool"]:
            r = R[i]; s = r["subject"]
            if s in r["src"] and r["rephrase"].count(s) == 1 and "{" not in r["rephrase"]:
                tm[r["src"].replace(s, "{}")].add(r["rephrase"].replace(s, "{}"))
        _ZT = {k: sorted(v) for k, v in tm.items()}
    return _ZT


def other_subjects(rec, ds, n, rng):
    rr = rec["requested_rewrite"]; s = rr["subject"]; rel = rr.get("relation_id"); P = pool(ds)
    cand = [x for x in P["by_rel"].get(rel, P["subj"]) if x != s] if rel else [x for x in P["subj"] if x != s]
    if len(cand) < n:
        cand = [x for x in P["subj"] if x != s]
    return rng.sample(cand, n)
