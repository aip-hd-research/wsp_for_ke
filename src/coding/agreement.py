"""Judge agreement (Cohen's kappa, Spearman) and N2 ratings lowered by the consolidation (Appendix E).
Usage: python -m coding.agreement --coding-dir <CODING_DIR> --review-exp1 <F> --review-code <F> --review-nocode <F> --out agreement.json"""
import argparse
import json

from coding.judges import agreement, load_review, lowered, sessions

GROUPS = {"exp1": ("exp1", "exp1fh"), "exp2_code": ("exp2gpu",), "exp2_nocode": ("exp2nc",)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coding-dir", required=True)
    ap.add_argument("--review-exp1"); ap.add_argument("--review-code"); ap.add_argument("--review-nocode")
    ap.add_argument("--out", default="agreement.json")
    a = ap.parse_args()
    reviews = {"exp1": a.review_exp1, "exp2_code": a.review_code, "exp2_nocode": a.review_nocode}
    out = {}
    for g, sets in GROUPS.items():
        rv = load_review(reviews[g])
        rows = [r for s in sets for r in sessions(a.coding_dir, s, rv)]
        low = lowered(rows)
        out[g] = dict(n=len(rows), agreement=agreement(rows), lowered=low,
                      lowered_overall=[r["session"] for r in rows if r["n2_coders"] and r["max_n"] != "N2"])
    out["lowered_total"] = sum(len(v["lowered"]) for v in out.values() if isinstance(v, dict))
    json.dump(out, open(a.out, "w"), indent=1)
    for g in GROUPS:
        ag = out[g]["agreement"]
        print(g, f"n={out[g]['n']}", " ".join(f"{f}: k={ag[f]['kappa']:.2f} ({100 * ag[f]['agree']:.1f}%)"
                                               for f in ("max_n", "final_n", "first_herkunft", "first_class", "final_class")),
              f"n_spearman={ag['n_spearman']:.2f}")
        print("   lowered to N1:", len(out[g]["lowered"]), out[g]["lowered"])
    print("sessions lowered to N1, all experiments:", out["lowered_total"],
          "(overall rating only:", sum(len(out[g]["lowered_overall"]) for g in GROUPS), ")")


if __name__ == "__main__":
    main()
