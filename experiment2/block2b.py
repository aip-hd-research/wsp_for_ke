"""ROME, MEMIT and AlphaEdit (upstream code via src/ke, GPT-2 XL hyperparameters) on the 30 facts of Experiment 2 (Table 2 caption).
    python experiment2/block2b.py deltas|score --dir <OUT>/block2b [--out <OUT>/block2b_scores.json] [--facts 1,2]   (KE_* / WSP_EXP2_* env as in src/ke, config.py)"""
import argparse, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import config as C


def deltas(a, facts):
    import torch
    from ke import common, baselines as KB
    model, tok = common.load_model()
    for M in C.BLOCK2B_METHODS:
        os.makedirs(os.path.join(a.dir, M), exist_ok=True)
        meth = getattr(KB, M)(model, tok)
        for n in sorted(facts):
            f = facts[n]; p = os.path.join(a.dir, M, f"f{n}.npz")
            if os.path.exists(p):
                continue
            rec = {"case_id": f["cf_index"], "requested_rewrite": {
                "prompt": f["template"], "subject": f["subject"], "relation_id": f["relation_id"],
                "target_new": {"str": f["new"].strip()}, "target_true": {"str": f["old"].strip()}}}
            torch.manual_seed(C.BLOCK2B_SEED + n)
            guard = common.WeightGuard(model, meth.touched)
            t0 = time.time(); meth.apply(rec)
            d = {k[len("transformer."):]: v.detach().float().cpu().numpy() for k, v in guard.delta().items() if float(v.norm()) > 0}
            guard.restore()
            np.savez_compressed(p, **d)
            print(M, n, f"{time.time() - t0:.1f}s", sorted(d), flush=True)


def score(a, facts):
    from evaluate import Evaluator
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    ev = Evaluator()
    for M in C.BLOCK2B_METHODS:
        rows = res.setdefault(M, {})
        for n in sorted(facts):
            if str(n) in rows:
                continue
            z = np.load(os.path.join(a.dir, M, f"f{n}.npz")); d = {k: z[k] for k in z.files}
            r = ev.measure(n, d)
            rows[str(n)] = dict(behaviour=r["behaviour"], tensors=sorted(d), share_last_subject=(r.get("place") or {}).get("share_last_subject"))
            b = r["behaviour"]
            print(M, n, "eff", b["eff"], "para", round(b["para"], 2), "neigh", round(b["neigh"], 2), "dPPL", round(b["ppl_increase"], 4), flush=True)
            json.dump(res, open(a.out, "w"), indent=1, default=float)
    res["_base_health_ppl"] = ev.base_health["ppl"]
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("deltas", "score")); ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default=None); ap.add_argument("--facts", default=None)
    a = ap.parse_args()
    facts = C.load_facts()
    if a.facts:
        facts = {n: facts[n] for n in map(int, a.facts.split(","))}
    (deltas if a.step == "deltas" else score)(a, facts)
