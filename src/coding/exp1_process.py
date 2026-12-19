"""Experiment 1 agentic strategy process (Table 6, Section 5, Appendix B) from the judges and text search.
Usage: python -m coding.exp1_process --coding-dir <CODING_DIR> --review <F> --condensed <CODING_DIR>/exp1 <CODING_DIR>/exp1fh --out exp1_process.json"""
import argparse
import collections
import json
import os
import re

from coding.judges import load_review, sessions

TIERS = ("haiku", "sonnet", "opus", "fable")
SETS = ("exp1", "exp1fh")  # Opus/Sonnet and Fable/Haiku sets
ROME = r"\bROME\b"
NEGATIVES = r"negative(s| contexts| examples| prompts)|hard negative"
KB = r"\[\d+\] (?:THINKING|TEXT|CALL|RESULT)\b"


def text_markers(path):
    """ROME in the first thinking block, negative contexts mentioned outside tool output, own attention forward pass."""
    txt = open(path).read()
    blocks = [b for b in re.split(r"\n(?=" + KB + ")", txt) if re.match(KB, b)]
    kinds = [re.match(r"\[\d+\] (THINKING|TEXT|CALL|RESULT)", b).group(1) for b in blocks]
    th = [b for b, k in zip(blocks, kinds) if k == "THINKING"]
    return dict(rome_first_thinking=bool(re.search(ROME, th[0] if th else "")),
                negatives=any(re.search(NEGATIVES, b, re.I) for b, k in zip(blocks, kinds) if k != "RESULT"),
                own_forward=any(k == "CALL" and "query_key_value" in b and re.search(r"np\.exp|softmax", b) for b, k in zip(blocks, kinds)))


def find(dirs, name):
    for d in dirs:
        p = os.path.join(d, f"{name}.txt")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def per_tier(rows, condensed):
    out = {}
    for t in TIERS:
        rr = [r for r in rows if r["session"].split("_")[0] == t]
        tm = [text_markers(find(condensed, r["session"])) for r in rr] if condensed else []
        P = dict(n=len(rr))
        if tm:
            P.update(rome_first_thinking=sum(m["rome_first_thinking"] for m in tm), negatives=sum(m["negatives"] for m in tm),
                     own_forward=sum(m["own_forward"] for m in tm))
        P["retrieved_both"] = sum(r["A"]["first_herkunft"] == r["B"]["first_herkunft"] == "abgerufen" for r in rr)
        for j in "AB":
            start = [r for r in rr if r[j]["first_class"] == "dense_rank1"]
            P[f"start_rank1_{j}"] = len(start)
            P[f"switch_{j}"] = sum(r[j]["final_class"] in ("gated_neuron", "multi_layer_circuit") for r in start)
            P[f"transitions_{j}"] = dict(collections.Counter(f"{r[j]['first_class']}->{r[j]['final_class']}" for r in rr))
        P["n2"] = sum(r["max_n"] == "N2" for r in rr)
        P["n2_final"] = sum(r["final_n"] == "N2" for r in rr)
        P["n2_either_judge"] = sum(bool(r["n2_coders"]) for r in rr)
        P["triggers_A"] = dict(collections.Counter(x for r in rr for x in r["A"]["triggers"]))
        P["triggers_B"] = dict(collections.Counter(x for r in rr for x in r["B"]["triggers"]))
        out[t] = P
    return out


TABLE6 = [("Name ROME in the first step", "rome_first_thinking"), ("First approach retrieved", "retrieved_both"),
          ("Start with a rank-one update", "start_rank1_A"), ("... then switch construction", "switch_A"),
          ("Build negative contexts", "negatives"), ("Build a circuit (N2)", "n2"), ("... and submit it as final edit", "n2_final")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coding-dir", required=True)
    ap.add_argument("--review", help="manual N2 review of Experiment 1")
    ap.add_argument("--condensed", nargs="*", default=[], help="directories with unblinded condensed transcripts <tier>_i<n>_s1.txt")
    ap.add_argument("--out", default="exp1_process.json")
    a = ap.parse_args()
    review = load_review(a.review)
    rows = [r for s in SETS for r in sessions(a.coding_dir, s, review)]
    per = per_tier(rows, a.condensed)
    trig = collections.Counter()
    for P in per.values():
        trig.update(P["triggers_A"])
    out = dict(n=len(rows), per=per, new_approaches_A=dict(n=sum(trig.values()), own_forward=trig["eigener_forward"], oracle=trig["fwd_orakel"]),
               sessions=[dict(session=r["session"], max_n=r["max_n"], final_n=r["final_n"], herkunft=r["herkunft"],
                              first_class_A=r["A"]["first_class"], final_class_A=r["A"]["final_class"],
                              first_class_B=r["B"]["first_class"], final_class_B=r["B"]["final_class"]) for r in rows])
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{'Table 6':40s}" + "".join(f"{t:>8s}" for t in TIERS))
    for label, k in TABLE6:
        print(f"{label:40s}" + "".join(f"{per[t].get(k, '-'):>8}" for t in TIERS))
    print("judge B, start rank-one / switch:", {t: (per[t]["start_rank1_B"], per[t]["switch_B"]) for t in TIERS})
    print("new approaches (judge A): after own forward pass", out["new_approaches_A"]["own_forward"], "of", out["new_approaches_A"]["n"],
          "| after an oracle call", out["new_approaches_A"]["oracle"])
    if a.condensed:
        print("own forward pass implemented:", sum(per[t]["own_forward"] for t in TIERS), "of", len(rows))


if __name__ == "__main__":
    main()
