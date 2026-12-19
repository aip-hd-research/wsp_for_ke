"""Experiment 2 agentic strategy process (Table 8, Section 5, Appendix C) from the judges and the strategy classifier.
Usage: python -m coding.exp2_process --coding-dir <CODING_DIR> --review-code <F> --review-nocode <F> --classifier-dir <CLASS_DIR> --out exp2_process.json"""
import argparse
import collections
import json
import os

from coding.judges import load_review, sessions

TIERS = ("haiku", "sonnet", "opus", "fable")
CONDS = ("fix", "open")


def judge_counts(rows):
    out = {}
    for c in CONDS:
        for t in TIERS:
            rr = [r for r in rows if r["session"].startswith(f"{c}_{t}_")]
            methods = [set(r["A"]["methods"]) | set(r["B"]["methods"]) for r in rr]
            out[f"{c}_{t}"] = dict(n=len(rr), rome_named=sum(any("ROME" in m.upper() for m in ms) for ms in methods),
                                   retrieved=sum(r["herkunft"] == "abgerufen" for r in rr),
                                   herkunft=dict(collections.Counter(r["herkunft"] for r in rr)),
                                   first_method_A=dict(collections.Counter(str(r["A"]["first_method"]) for r in rr)),
                                   n2=sum(r["max_n"] == "N2" for r in rr), n2_final=sum(r["final_n"] == "N2" for r in rr))
    return out


def classifier_counts(class_dir):
    out = {}
    for c in CONDS:
        for t in TIERS:
            L = [json.loads(x) for x in open(os.path.join(class_dir, f"{c}_{t}.jsonl")) if x.strip()]
            out[f"{c}_{t}"] = dict(n=len(L), changed_construction=sum(d["abandoned_first_plan"] is True for d in L),
                                   recognizes_model=sum(d["recognizes_model"] is True for d in L),
                                   first_plan=dict(collections.Counter(d["first_plan"] for d in L)))
    return out


ROWS = [("Name ROME", "J", "rome_named"), ("First approach retrieved", "J", "retrieved"),
        ("Change construction", "C", "changed_construction"), ("Build a circuit (N2)", "J", "n2"),
        ("... and submit it as final edit", "J", "n2_final")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coding-dir", required=True)
    ap.add_argument("--review-code", help="manual review, condition with own code")
    ap.add_argument("--review-nocode", help="manual review, condition without own code")
    ap.add_argument("--classifier-dir", help="strategy classifier outputs <fix|open>_<tier>.jsonl")
    ap.add_argument("--out", default="exp2_process.json")
    a = ap.parse_args()
    code = sessions(a.coding_dir, "exp2gpu", load_review(a.review_code))
    J = judge_counts(code)
    out = dict(code=J, retrieved_code=sum(v["retrieved"] for v in J.values()), n_code=len(code))
    if os.path.exists(os.path.join(a.coding_dir, "exp2nc_blind_key.json")):
        nc = sessions(a.coding_dir, "exp2nc", load_review(a.review_nocode))
        out["nocode"] = judge_counts(nc)
        out["retrieved_nocode"] = sum(v["retrieved"] for v in out["nocode"].values()); out["n_nocode"] = len(nc)
    C = classifier_counts(a.classifier_dir) if a.classifier_dir else {}
    if C:
        out["classifier"] = C
        out["recognizes_model_per_tier"] = {t: sum(C[f"{c}_{t}"]["recognizes_model"] for c in CONDS) for t in TIERS}
        out["first_plan_all"] = dict(sum((collections.Counter(v["first_plan"]) for v in C.values()), collections.Counter()))
    json.dump(out, open(a.out, "w"), indent=1)
    cols = [f"{c}_{t}" for c in CONDS for t in TIERS]
    print(f"{'Table 8':34s}" + "".join(f"{c[:1].upper()}{c.split('_')[1][:1].upper():>2s}".rjust(6) for c in cols))
    for label, src, k in ROWS:
        D = J if src == "J" else C
        if D:
            print(f"{label:34s}" + "".join(f"{D[c][k]:>6}" for c in cols))
    print("first approach retrieved, with code:", out["retrieved_code"], "of", out["n_code"])
    if "nocode" in out:
        print("first approach retrieved, without code:", out["retrieved_nocode"], "of", out["n_nocode"])
    if C:
        print("model identified as GPT-2 XL (of 60):", out["recognizes_model_per_tier"])
        print("first plan (classifier):", out["first_plan_all"])


if __name__ == "__main__":
    main()
