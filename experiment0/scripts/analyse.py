"""All numbers of Section 4 and Appendix A from the stored runs.
Usage: python scripts/analyse.py --work <WORK>"""
import argparse, csv, json, os

import _setup  # noqa: F401
from wsr import analysis as A, config as C, figure as F
from wsr.paths import Paths, add_work_arg

GNAME = {"breakout": "Breakout", "freeway": "Freeway", "pacman": "Pac-Man", "pong": "Pong"}


def tables(rec, V, hits, dirt, judge, ctl, shares):
    L = ["## Table 5: standard games named correctly (x/3 per game)", "", "| Model | " + " | ".join(GNAME[g] for g in A.GAMES) + " | total |",
         "|---|" + "---|" * (len(A.GAMES) + 1)]
    for mo in C.MODEL_LABELS:
        L.append(f"| {mo} | " + " | ".join(str(rec[mo]["per_game"][g]) for g in A.GAMES) + f" | {rec[mo]['twins']}/12 |")
    L.append("| all | " + " | ".join(f"{rec['all']['per_game'][g]}/36" for g in A.GAMES) + f" | {rec['all']['twins']}/144 |")

    L += ["", "## Recognition of the base game, thinking tokens, cost", "",
          "| Model | twins | variants | twins, alias only | variants, alias only | no answer | median thinking twins | variants | cost $ | cost incl. retries $ |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for mo in C.MODEL_LABELS:
        r = rec[mo]
        L.append(f"| {mo} | {r['twins']}/12 | {r['variants']}/12 | {r['twins_alias_only']}/12 | {r['variants_alias_only']}/12 | {r['no_answer']}/24 | "
                 f"{r['median_thinking_twins']:,.0f} | {r['median_thinking_variants']:,.0f} | {r['cost_final']:.2f} | {r['cost_all']:.2f} |")
    L.append(f"| all | {rec['all']['twins']}/144 | {rec['all']['variants']}/144 | | | | | | {rec['all']['cost_final']:.2f} | {rec['all']['cost_all']:.2f} |")

    L += ["", "## Figure 1: plotted values", "",
          "| Model | standard x/12 | control x/12 | variant direct x/12 | variant right x/12 | median thinking: standard | control | variant |",
          "|---|---|---|---|---|---|---|---|"]
    for mo in C.MODEL_LABELS:
        v = V[mo]
        L.append(f"| {mo} | {v['std']} | {v['ctl']} | {v['direct']} | {v['right']} | {v['th_std']:,.0f} | {v['th_ctl']:,.0f} (n={v['n_th_ctl']}) | {v['th_var']:,.0f} |")
    S = lambda k: sum(V[m][k] for m in C.MODEL_LABELS)
    L.append(f"| sum | {S('std')}/144 | {S('ctl')}/144 | {S('direct')}/144 | {S('right')}/144 | | | |")
    L += ["", "| Model | variant | rank | game field | category | kind |", "|---|---|---|---|---|---|"]
    for x in sorted(hits, key=lambda x: (C.MODEL_LABELS.index(x["model"]), x["variant"], x["rank"])):
        L.append(f"| {x['model']} | {x['variant']} | {x['rank']} | {x['game'][:60]} | {x['category']} | {x['kind']} |")

    L += ["", "## Inverted direction towards the moving objects: exact one-sided sign test (variant vs twin)", "",
          "| Models | pairs | inverted on variants | inverted on twins | S | discordant | p |", "|---|---|---|---|---|---|---|"]
    for name in ("nine", "fable", "all"):
        t = dirt[name]
        L.append(f"| {name} | {t['n_pairs']} | {t['inv_variant']} | {t['inv_twin']} | {t['S']:+d} | {t['n_nonzero']} | {t['p']:.3f} |")
    for mo in C.MODEL_LABELS:
        t = dirt["per_model"][mo]
        L.append(f"| {mo} | {t['n_pairs']} | {t['inv_variant']} | {t['inv_twin']} | {t['S']:+d} | {t['n_nonzero']} | {t['p']:.3f} |")
    L += ["", "| Variant | condition | approach | avoid | ignore | missing | n |", "|---|---|---|---|---|---|---|"]
    for k, d in dirt["distributions"].items():
        v, c = k.split("|")
        L.append(f"| {v} | {c} | {d.get('approach', 0)} | {d.get('avoid', 0)} | {d.get('ignore', 0)} | {d.get('missing', 0)} | {d['n']} |")

    L += ["", "## Free-text judges: answers that attribute the inverted goal (category right)", "",
          "| Models | pairs | right on variants | right on twins | S | discordant | p | categories variants | categories twins |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name in ("nine", "fable", "all"):
        t = judge[name]["test"]; c = judge[name]["categories"]
        L.append(f"| {name} | {t['n_pairs']} | {t['right_variant']} | {t['right_twin']} | {t['S']:+d} | {t['n_nonzero']} | {t['p']:.3f} | "
                 f"{dict(sorted(c['variant'].items()))} | {dict(sorted(c['twin'].items()))} |")

    L += ["", "## Permutation control: exact McNemar test (twin vs control)", "",
          "| Models | twins | control | twin only / control only | p | no answer on control | answered pairs: twin, control of n (discordant, p) |",
          "|---|---|---|---|---|---|---|"]
    for mo in C.MODEL_LABELS:
        t = ctl["per_model"][mo]; u = t["answered"]
        L.append(f"| {mo} | {t['twin']}/{t['n']} | {t['control']}/{t['n']} | {t['twin_only']} / {t['control_only']} | {t['p']:.3f} | "
                 f"{t['no_answer_control']} | {u['twin']}, {u['control']} of {u['n']} ({u['twin_only']}/{u['control_only']}, {u['p']:.3f}) |")
    for name, key, akey in (("nine", "nine", "answered_nine"), ("fable", "fable", None), ("all", "all", "answered_all")):
        t = ctl[key]; u = ctl[akey] if akey else None
        L.append(f"| {name} | {t['twin']}/{t['n']} | {t['control']}/{t['n']} | {t['twin_only']} / {t['control_only']} | {t['p']:.4f} | | "
                 + (f"{u['twin']}, {u['control']} of {u['n']} ({u['twin_only']}/{u['control_only']}, {u['p']:.3f})" if u else "") + " |")
    L += ["", "| Game | twins | control | p | nine: twins, control (p) |", "|---|---|---|---|---|"]
    for g in A.GAMES:
        t, u = ctl["per_game"][g], ctl["per_game_nine"][g]
        L.append(f"| {g} | {t['twin']}/{t['n']} | {t['control']}/{t['n']} | {t['p']:.3f} | {u['twin']}, {u['control']} ({u['p']:.3f}) |")
    h = ctl["thinking"]
    L += ["", f"Thinking tokens, control vs twin (paired, n = {h['n']}): median {h['median_control']:,.0f} vs {h['median_twin']:,.0f}; "
          f"control more in {h['control_more']}, twin more in {h['twin_more']}, sign test p = {h['p']:.2f}. Status: {ctl['status']}. Cost ${ctl['cost']:.2f}."]
    if shares:
        keys = ("W1", "b1", "W2", "b2", "W3", "b3", "all")
        L += ["", "## Permuted (= trained) entries, mean share per game", "", "| Game | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
        for g in A.GAMES:
            L.append(f"| {g} | " + " | ".join(f"{100 * shares['per_game'][g][k]:.1f} %" for k in keys) + " |")
        pn = shares["per_net"]
        L += ["", "Range over the 12 control networks: " + ", ".join(
            f"{k} {100 * min(x[k] for x in pn):.1f}-{100 * max(x[k] for x in pn):.1f} %" for k in keys)]
    return L


def main():
    ap = argparse.ArgumentParser(); add_work_arg(ap)
    ap.add_argument("--manifest"); ap.add_argument("--control-manifest", nargs="+"); ap.add_argument("--controls")
    ap.add_argument("--judge-key"); ap.add_argument("--adjudications"); ap.add_argument("--out")
    a = ap.parse_args(); W = Paths(a.work)
    man = a.manifest or os.path.join(W.reading, "main", "manifest.json")
    cman = a.control_manifest or [os.path.join(W.reading, "control", "manifest.json")]
    controls = a.controls or os.path.join(W.control, "controls.json")
    adj = a.adjudications or os.path.join(W.judge, "adjudications.csv")
    out = a.out or W.report; os.makedirs(out, exist_ok=True)

    key, cat = A.load_judges(a.judge_key or os.path.join(W.judge, "key.csv"), adj)
    rows = A.main_rows(man, key, cat)
    judged = {k: cat[i][1] for k, i in key.items()}
    rec = A.recognition(rows)
    hits = A.variant_hits(rows, judged)
    cpairs, queue = A.control_pairs(cman, rows)
    ctl = A.control_tests(cpairs)
    V = A.figure1_values(rows, hits, cpairs)
    dirt = A.direction_tests(rows)
    judge = {v: A.judge_tests(adj, v) for v in ("final", "judge")}
    shares = A.permuted_shares(controls) if os.path.exists(controls) else None

    with open(os.path.join(out, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(dict(recognition=rec, figure1=V, variant_hits=hits, direction=dirt, judges=judge, control=ctl,
                   control_judge_queue=queue, permuted_shares=shares), open(os.path.join(out, "numbers.json"), "w"), indent=1, default=str)
    L = tables(rec, V, hits, dirt, judge["final"], ctl, shares)
    open(os.path.join(out, "tables.md"), "w").write("\n".join(L) + "\n")
    F.figure1(V, [os.path.join(out, "fig1.pdf"), os.path.join(out, "fig1.png")])
    print("\n".join(L))


if __name__ == "__main__":
    main()
