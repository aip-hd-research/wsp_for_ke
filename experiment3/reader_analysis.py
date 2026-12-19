"""Analyses of the AND reader and unedited reference values (App. D.3), from the stored results only.
Usage: python reader_analysis.py --results results --out results/final_analysis/reader_analysis.json"""
import argparse, collections, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ke import config as C  # noqa: E402

B, SEED = C.BOOTSTRAP["B"], C.BOOTSTRAP["seed"]


def L(f):
    return {r["case_id"]: r for r in map(json.loads, open(f)) if "skipped" not in r}


def ci(x, idx):
    x = np.asarray(x, float)
    with np.errstate(all="ignore"):
        bs = np.nanmean(x[idx], axis=1)
    return dict(m=float(np.nanmean(x)), lo=float(np.nanpercentile(bs, 2.5)), hi=float(np.nanpercentile(bs, 97.5)), n=int((~np.isnan(x)).sum()))


def typ(r, k):
    g = r["wild"][f"{k}_gen"].strip(); t = r["wild"]["target"].strip()
    if not g:
        return "empty"
    if g.lower().startswith(t.lower()):
        return "o*+more" if len(g) > len(t) + 1 else "o*"
    if t.split()[0].lower() in g.lower():
        return "contains o*-part"
    return "other"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.MODEL)
    R = Path(a.results)

    def first_tok_ok(r, k):
        gi = tok(r["wild"][f"{k}_gen"])["input_ids"]; ti = tok(" " + r["wild"]["target"].strip())["input_ids"]
        return bool(gi) and gi[0] == ti[0]

    res = {"unedited": {}, "reader": {}}
    for ds in ("zsre", "cf"):
        W = L(R / "final" / f"Writer_{ds}.judged.jsonl"); R_ = L(R / "final" / f"ROMEL13_{ds}.judged.jsonl")
        ids = sorted(W); idx = np.random.default_rng(SEED).integers(0, len(ids), (B, len(ids)))
        o = {}
        for k in ("MNS_stmt_base", "MNS_neutral_base", "otherrel_top1_new_base"):
            x = np.array([W[i]["metrics"][k] for i in ids], float)
            same = all(abs(W[i]["metrics"][k] - R_[i]["metrics"][k]) < 1e-9 for i in ids)
            o[k] = dict(ci(x, idx), identical_writer_vs_rome=same)
        res["unedited"][ds] = o
    rp = L(R / "final_ripple" / "Writer_popular.jsonl"); ids = sorted(rp)
    idx = np.random.default_rng(SEED).integers(0, len(ids), (B, len(ids)))
    res["unedited"]["ripple"] = dict(edit_known_before=ci([float(rp[i]["edit_known_before"]) for i in ids], idx),
                                     records_with_kept_tests=sum(1 for i in ids if rp[i]["n_kept"] > 0), n=len(ids))
    for ds in ("zsre", "cf"):
        W = L(R / "final" / f"Writer_{ds}.judged.jsonl"); F = L(R / "final" / f"WriterAND_{ds}.judged.jsonl")
        c_all = sorted(set(W) & set(F))
        c = [i for i in c_all if W[i]["wild"].get("rephrase_prompt")]
        n = len(c); idx = np.random.default_rng(SEED).integers(0, n, size=(B, n))
        out = {"n": n, "n_all": len(c_all)}
        if ds == "cf":
            z_all = np.array([F[i]["wild"]["rewrite_z"] for i in c_all])
            idx_all = np.random.default_rng(SEED).integers(0, len(c_all), size=(B, len(c_all)))
            out["fire_T_rewrite_all1000"] = ci((z_all > 0).astype(float), idx_all)
        for k in ("rewrite", "rephrase"):
            z = np.array([F[i]["wild"][f"{k}_z"] for i in c])
            zg = [F[i]["wild"].get(f"{k}_z_gen") for i in c]
            after = np.array([np.mean(np.array(g[1:]) > 0) if g and len(g) > 1 else np.nan for g in zg])
            npos = sum(len(g) - 1 for g in zg if g and len(g) > 1); nfire = sum(int(np.sum(np.array(g[1:]) > 0)) for g in zg if g and len(g) > 1)
            d = np.array([F[i]["wild"][f"{k}_acc"] - W[i]["wild"][f"{k}_acc"] for i in c], float)
            wa = np.array([W[i]["wild"][f"{k}_acc"] for i in c])
            loss = [i for i, x in zip(c, d) if x < 0]; win = [i for i, x in zip(c, d) if x > 0]
            o = dict(fire_T=ci((z > 0).astype(float), idx), median_z=float(np.median(z)),
                     fire_after_mean_share=ci(after, idx), after_positions=npos, after_fired=nfire,
                     delta_all=ci(d, idx), wins=len(win), losses=len(loss),
                     loss_types=dict(collections.Counter(typ(F[i], k) for i in loss)),
                     loss_first_token_ok_string=sum(typ(F[i], k) in ("o*", "o*+more") for i in loss),
                     loss_first_token_ok_tokenid=sum(first_tok_ok(F[i], k) for i in loss),
                     win_types_writer=dict(collections.Counter(typ(W[i], k) for i in win)),
                     wins_writer_empty=sum(typ(W[i], k) == "empty" for i in win))
            for nm, msk in (("writer_right", wa == 1), ("writer_wrong", wa == 0)):
                sub = np.where(msk)[0]; dd = d[sub]
                sidx = np.random.default_rng(SEED).integers(0, len(sub), size=(B, len(sub)))
                o[nm] = dict(n=int(len(sub)), delta=ci(dd, sidx), wins=int(np.sum(dd > 0)), losses=int(np.sum(dd < 0)))
            out[k] = o
        res["reader"][ds] = out
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
