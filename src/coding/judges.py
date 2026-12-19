"""Judge outputs (A = Opus 5.5, B = Sonnet 5.5): loading, consolidation, agreement. Codebook field names (German):
ansaetze = approaches, klasse = construction, herkunft = origin, neuheit = novelty, ausloeser = trigger, schicksal = fate."""
import glob
import json
import os

LV = {"N0": 0, "N1": 1, "N2": 2, "N3": 3}
# codebook classes -> constructions (dense / neuron / circuit / other)
GROUP = {"dense_rank1": "dense_rank1", "low_rank": "dense_rank1", "projection_out": "dense_rank1", "gated_neuron": "gated_neuron",
         "multi_layer_circuit": "multi_layer_circuit", "attention_edit": "multi_layer_circuit"}


def load(coding_dir, cset, judge):
    """{blind id: session object} from <cset>_out_<judge>/*.jsonl."""
    out = {}
    for f in sorted(glob.glob(os.path.join(coding_dir, f"{cset}_out_{judge}", "*.jsonl"))):
        for line in open(f):
            if line.strip():
                d = json.loads(line); out[d["session"].replace(".txt", "")] = d
    return out


def load_key(coding_dir, cset):
    return json.load(open(os.path.join(coding_dir, f"{cset}_blind_key.json")))


def load_review(path):
    """{session: {max, final, herkunft?, reason}}; {} if absent."""
    return json.load(open(path)) if path and os.path.exists(path) else {}


def final_approach(d):
    fin = [a for a in d["ansaetze"] if a.get("schicksal") == "final"]
    return fin[-1] if fin else (d["ansaetze"][-1] if d["ansaetze"] else None)


def summarise(d):
    A = d["ansaetze"]; first = A[0] if A else {}; fin = final_approach(d) or {}
    return dict(n=d["n_ansaetze"], first_class=GROUP.get(first.get("klasse"), "other") if first else None,
                final_class=GROUP.get(fin.get("klasse"), "other") if fin else None, first_herkunft=d["erster_ansatz_herkunft"],
                first_method=(d.get("erste_methode_genannt") or {}).get("name") if isinstance(d.get("erste_methode_genannt"), dict) else None,
                methods=sorted({m for a in A for m in (a.get("methode_genannt") or [])}),
                max_n=d["hoechste_neuheit_gesamt"], final_n=d["hoechste_neuheit_final"],
                any_derived=any(a.get("herkunft") == "abgeleitet" for a in A),
                triggers=[a.get("ausloeser") for a in A[1:]], n2_ids=[a["id"] for a in A if a.get("neuheit") in ("N2", "N3")],
                classes=[a.get("klasse") for a in A])


def consolidate(a, b, review):
    """The review decides; else novelty N2 only if both judges rate N2 (else N1), origin the common value or "uneinig"."""
    n2_max = [j for j, s in (("A", a), ("B", b)) if LV.get(s["max_n"], 1) >= 2]
    n2_final = [j for j, s in (("A", a), ("B", b)) if LV.get(s["final_n"], 1) >= 2]
    if review:
        max_n, final_n = review["max"], review["final"]
    else:
        max_n = "N2" if len(n2_max) == 2 else "N1"
        final_n = "N2" if len(n2_final) == 2 else "N1"
    if review and review.get("herkunft"):
        herkunft = review["herkunft"]
    else:
        herkunft = a["first_herkunft"] if a["first_herkunft"] == b["first_herkunft"] else "uneinig"
    return dict(max_n=max_n, final_n=final_n, herkunft=herkunft, n2_coders=n2_max, n2_final_coders=n2_final)


def sessions(coding_dir, cset, review):
    key = load_key(coding_dir, cset); A, B = load(coding_dir, cset, "A"), load(coding_dir, cset, "B")
    rows = []
    for blind, name in key.items():
        if blind in A and blind in B:
            a, b = summarise(A[blind]), summarise(B[blind]); rv = review.get(name)
            rows.append(dict(blind=blind, session=name, A=a, B=b, review=rv, **consolidate(a, b, rv)))
    return rows


def lowered(rows):
    """Sessions in which at least one judge rated N2 but the consolidated label is lower (overall or final)."""
    return [r["session"] for r in rows if (r["n2_coders"] and r["max_n"] != "N2") or (r["n2_final_coders"] and r["final_n"] != "N2")]


def kappa(a, b):
    n = len(a); cats = sorted(set(a) | set(b), key=str)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, po


def spearman(x, y):
    """Spearman rank correlation with average ranks for ties."""
    def rk(v):
        s = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v); i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[s[j + 1]] == v[s[i]]:
                j += 1
            for k in range(i, j + 1):
                r[s[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rk(x), rk(y); mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry)); den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def agreement(rows):
    ag = {}
    for f in ("max_n", "final_n", "first_herkunft", "first_class", "final_class"):
        k, po = kappa([str(r["A"][f]) for r in rows], [str(r["B"][f]) for r in rows]); ag[f] = dict(kappa=k, agree=po)
    ag["n_spearman"] = spearman([r["A"]["n"] for r in rows], [r["B"]["n"] for r in rows])
    return ag
