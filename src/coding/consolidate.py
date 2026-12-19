"""Consolidated coding per session (judges A and B plus manual review), one JSON line per session.
Usage: python -m coding.consolidate --coding-dir <CODING_DIR> --set exp2nc --review <F> --out <CODING_DIR>/exp2nc_coding_final.jsonl"""
import argparse
import json

from coding.judges import load_review, sessions


def final_rows(coding_dir, sets, review):
    rows = [r for s in sets for r in sessions(coding_dir, s, review)]
    return [dict(session=r["session"], blind=r["blind"], max_n=r["max_n"], final_n=r["final_n"], herkunft_first=r["herkunft"],
                 n_A=r["A"]["n"], n_B=r["B"]["n"], first_method_A=r["A"]["first_method"],
                 methods_named=sorted(set(r["A"]["methods"]) | set(r["B"]["methods"])),
                 final_class_A=r["A"]["final_class"], final_class_B=r["B"]["final_class"], reviewed=bool(r["review"]), review=r["review"])
            for r in sorted(rows, key=lambda r: r["session"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coding-dir", required=True)
    ap.add_argument("--set", nargs="+", required=True, help="coding set(s), e.g. exp1 exp1fh, exp2gpu, exp2nc")
    ap.add_argument("--review", help="manual review file (N2 ratings and origin conflicts)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = final_rows(a.coding_dir, a.set, load_review(a.review))
    with open(a.out, "w") as fo:
        for d in rows:
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(len(rows), "sessions written to", a.out)


if __name__ == "__main__":
    main()
