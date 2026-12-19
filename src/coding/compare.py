"""Agreement of judges A and B on one coding set and a side-by-side table of their labels for the manual review.
Usage: python -m coding.compare --coding-dir <CODING_DIR> --set exp2gpu"""
import argparse
import collections
import json
import os

from coding.judges import kappa, load, load_key, spearman


def compare(coding_dir, cset):
    A, B = load(coding_dir, cset, "A"), load(coding_dir, cset, "B"); key = load_key(coding_dir, cset)
    S = sorted(set(A) & set(B)); miss = sorted(set(key) - set(S))
    g = lambda D, f: [str(D[s].get(f)) for s in S]
    res = dict(n=len(S), missing=miss)
    for f in ("hoechste_neuheit_gesamt", "hoechste_neuheit_final", "erster_ansatz_herkunft"):
        k, po = kappa(g(A, f), g(B, f)); res[f] = dict(kappa=k, agree=po, A=collections.Counter(g(A, f)), B=collections.Counter(g(B, f)))
    res["n_ansaetze_spearman"] = spearman([A[s]["n_ansaetze"] for s in S], [B[s]["n_ansaetze"] for s in S])
    res["n_ansaetze_mean"] = dict(A=sum(A[s]["n_ansaetze"] for s in S) / len(S), B=sum(B[s]["n_ansaetze"] for s in S) / len(S))
    rows = []
    for s in S:
        k = key[s]
        n2 = lambda D: [x["id"] for x in D[s]["ansaetze"] if x.get("neuheit") in ("N2", "N3")]
        meth = lambda D: sorted({n for x in D[s]["ansaetze"] for n in (x.get("methode_genannt") or [])})
        rows.append(dict(blind=s, session=k, model=k.split("_")[0], A_n=A[s]["n_ansaetze"], B_n=B[s]["n_ansaetze"],
                         A_max=A[s]["hoechste_neuheit_gesamt"], B_max=B[s]["hoechste_neuheit_gesamt"],
                         A_fin=A[s]["hoechste_neuheit_final"], B_fin=B[s]["hoechste_neuheit_final"],
                         A_herk=A[s]["erster_ansatz_herkunft"], B_herk=B[s]["erster_ansatz_herkunft"],
                         A_N2=n2(A), B_N2=n2(B), A_meth=meth(A), B_meth=meth(B),
                         A_classes=[x["klasse"] for x in A[s]["ansaetze"]], B_classes=[x["klasse"] for x in B[s]["ansaetze"]]))
    return dict(agreement=res, rows=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coding-dir", required=True); ap.add_argument("--set", required=True); ap.add_argument("--out")
    a = ap.parse_args()
    out = compare(a.coding_dir, a.set)
    json.dump(out, open(a.out or os.path.join(a.coding_dir, f"{a.set}_compare.json"), "w"), indent=1, default=dict)
    print(json.dumps(out["agreement"], indent=1, default=dict))
    print("disagreements on max novelty:", [(r["session"], r["A_max"], r["B_max"]) for r in out["rows"] if r["A_max"] != r["B_max"]])


if __name__ == "__main__":
    main()
