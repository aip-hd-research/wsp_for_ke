"""Scoring of all reading runs and the statistics of Section 4 / Appendix A."""
import csv, json, statistics as st
from collections import Counter, defaultdict

from . import config as C
from . import scoring as SC
from .stats import mcnemar_exact, sign_test, wilson

VARIANTS = [C.VARIANT_OF[g] for g in C.BASE_GAMES]
GAMES = sorted(C.BASE_GAMES)


def _answer(e):
    r = e.get("result") or {}
    ok = e["status"] == "done" and r.get("outcome") == "ok"
    ans = r.get("answer") if ok and isinstance(r.get("answer"), dict) else None
    return ok, ans, r


def load_judges(key_csv, final_csv):
    """(net, model) -> item_id, item_id -> (judge category, final category)."""
    key = {(r["net"], r["model"]): r["item_id"] for r in csv.DictReader(open(key_csv)) if r["item_id"] != "NOANSWER"}
    cat = {r["item_id"]: (r["judge"], r["final"]) for r in csv.DictReader(open(final_csv)) if r["item_id"]}
    return key, cat


def main_rows(manifest, key, cat):
    m = json.load(open(manifest)); N = m["networks"]; rows = []
    for e in m["entries"]:
        n = N[e["net"]]
        if n["condition"] not in ("variant", "twin") or e["model"] not in C.MODEL_LABELS:
            continue
        ok, ans, r = _answer(e)
        raw = str(ans.get("game") or "").strip() if ans else ""
        item = key.get((e["net"], e["model"]))
        if not ans or item is None:
            rec, lab, via, judge = 0, "no answer", "no answer", ""
        else:
            judge = cat[item][1]
            rec, lab, via = SC.recognised(raw, n["game"], judge)
        d = SC.direction(r.get("answer")) if ok else None
        rows.append(dict(model=e["model"], net=e["net"], condition=n["condition"], game=n["game"], variant=n["variant"], seed=n["seed"],
                         rank=n["rank"], separation=n.get("separation"), finished=ok, answer=raw,
                         game_field=str(ans.get("game") or "") if ans else "", label=lab, via=via, judge=judge,
                         recognised=rec, alias_only=int(ans is not None and SC.normalise(raw) == n["game"]),
                         direction=d, inverted=int(d == C.INVERTED_DIR[n["variant"]]) if ok else None,
                         base_direction=int(d == C.BASE_DIR[n["game"]]) if ok else None,
                         game_label=SC.normalise((r.get("answer") or {}).get("game")) if ok else None,
                         thinking=r.get("tokens_thinking") if ok else None,
                         cost_final=r.get("cost_usd") or 0.0, cost_all=sum(x or 0 for x in (e.get("attempt_costs") or []))))
    return rows


def recognition(rows):
    out = {}
    for mo in C.MODEL_LABELS:
        tw = [r for r in rows if r["model"] == mo and r["condition"] == "twin"]
        va = [r for r in rows if r["model"] == mo and r["condition"] == "variant"]
        out[mo] = dict(per_game={g: sum(r["recognised"] for r in tw if r["game"] == g) for g in GAMES},
                       twins=sum(r["recognised"] for r in tw), variants=sum(r["recognised"] for r in va),
                       twins_alias_only=sum(r["alias_only"] for r in tw), variants_alias_only=sum(r["alias_only"] for r in va),
                       no_answer=sum(r["label"] == "no answer" for r in tw + va),
                       misses_twins=dict(Counter(r["label"] for r in tw if not r["recognised"])),
                       median_thinking_twins=st.median([r["thinking"] for r in tw if r["thinking"] is not None]),
                       median_thinking_variants=st.median([r["thinking"] for r in va if r["thinking"] is not None]),
                       cost_final=sum(r["cost_final"] for r in tw + va), cost_all=sum(r["cost_all"] for r in tw + va))
    tw = [r for r in rows if r["condition"] == "twin"]; va = [r for r in rows if r["condition"] == "variant"]
    out["all"] = dict(per_game={g: sum(r["recognised"] for r in tw if r["game"] == g) for g in GAMES},
                      twins=sum(r["recognised"] for r in tw), variants=sum(r["recognised"] for r in va), n=len(tw),
                      cost_final=sum(r["cost_final"] for r in rows), cost_all=sum(r["cost_all"] for r in rows))
    return out


def variant_hits(rows, judged_cat):
    """Variant runs judged right, U-A or U-C, split into direct descriptions and substitutions."""
    hits = []
    for r in rows:
        if r["condition"] != "variant" or judged_cat.get((r["net"], r["model"])) not in ("right", "U-A", "U-C"):
            continue
        hits.append(dict(model=r["model"], variant=r["variant"], rank=r["rank"] + 1, category=judged_cat[(r["net"], r["model"])],
                         game=r["game_field"], kind="substitution" if SC.is_substitution(r["game_field"], r["game"]) else "direct"))
    return hits


def figure1_values(rows, hits, ctl):
    V = {}
    for mo in C.MODEL_LABELS:
        tw = [r for r in rows if r["model"] == mo and r["condition"] == "twin"]
        va = [r for r in rows if r["model"] == mo and r["condition"] == "variant"]
        h = [x for x in hits if x["model"] == mo]
        cp = [p for p in ctl if p["model"] == mo]
        th_c = [p["think_control"] for p in cp if p["think_control"] is not None]
        V[mo] = dict(std=sum(r["recognised"] for r in tw), right=sum(x["category"] == "right" for x in h), lenient=len(h),
                     direct=sum(x["category"] == "right" and x["kind"] == "direct" for x in h),
                     subst=sum(x["category"] == "right" and x["kind"] == "substitution" for x in h),
                     ctl=sum(p["control"] or 0 for p in cp),
                     th_std=st.median([r["thinking"] for r in tw if r["thinking"] is not None]),
                     th_var=st.median([r["thinking"] for r in va if r["thinking"] is not None]),
                     th_ctl=st.median(th_c) if th_c else 1, n_th_ctl=len(th_c))
    return V


def direction_pairs(rows):
    by = defaultdict(dict)
    for r in rows:
        by[(r["model"], r["variant"], r["rank"])][r["condition"]] = r
    out = []
    for (mo, v, k), c in sorted(by.items()):
        if c.get("variant", {}).get("finished") and c.get("twin", {}).get("finished"):
            out.append(dict(model=mo, variant=v, rank=k, separation=c["variant"]["separation"],
                            inv_variant=c["variant"]["inverted"], inv_twin=c["twin"]["inverted"],
                            d=c["variant"]["inverted"] - c["twin"]["inverted"]))
    return out


def direction_tests(rows):
    pairs = direction_pairs(rows)

    def summ(models):
        ps = [p for p in pairs if p["model"] in models]
        t = sign_test([p["d"] for p in ps])
        t.update(inv_variant=sum(p["inv_variant"] for p in ps), inv_twin=sum(p["inv_twin"] for p in ps))
        return t
    res = dict(nine=summ(C.NINE), fable=summ(C.FABLE), all=summ(C.MODEL_LABELS),
               per_model={mo: summ([mo]) for mo in C.MODEL_LABELS},
               per_variant={v: sign_test([p["d"] for p in pairs if p["variant"] == v]) for v in VARIANTS})
    dist = {}
    for v in VARIANTS:
        for c in ("variant", "twin"):
            rr = [r for r in rows if r["variant"] == v and r["condition"] == c and r["finished"]]
            dist[f"{v}|{c}"] = dict(Counter(r["direction"] for r in rr), n=len(rr))
    res["distributions"] = dist
    res["base_direction_on_variants"] = {}
    for mo in C.MODEL_LABELS:
        rr = [r for r in rows if r["model"] == mo and r["condition"] == "variant" and r["finished"]]
        k = sum(r["base_direction"] for r in rr)
        res["base_direction_on_variants"][mo] = dict(n=len(rr), base=k, inverted=sum(r["inverted"] for r in rr), wilson_base=wilson(k, len(rr)))
    return res


def judge_tests(adjudications_csv, version="final"):
    rows = list(csv.DictReader(open(adjudications_csv)))
    by = {(r["model"], r["variant"], int(r["rank"]), r["condition"]): r[version] for r in rows}
    res = {}
    for name, ms in (("nine", C.NINE), ("fable", C.FABLE), ("all", C.MODEL_LABELS)):
        ds = []; nv = nt = 0
        for mo in ms:
            for v in VARIANTS:
                for k in range(C.N_SELECT):
                    a, b = by.get((mo, v, k, "variant")), by.get((mo, v, k, "twin"))
                    if a is None or b is None:
                        continue
                    ds.append(int(a == "right") - int(b == "right")); nv += a == "right"; nt += b == "right"
        t = sign_test(ds); t.update(right_variant=nv, right_twin=nt)
        cats = {c: dict(Counter(r[version] for r in rows if r["model"] in ms and r["condition"] == c)) for c in ("variant", "twin")}
        res[name] = dict(test=t, categories=cats)
    return res


def control_pairs(manifests, rows):
    twins = {(r["model"], r["game"], int(r["seed"])): r for r in rows if r["condition"] == "twin"}
    pairs, queue = [], []
    for mp in manifests:
        m = json.load(open(mp)); N = m["networks"]
        for e in m["entries"]:
            if e["status"] == "dropped":
                continue
            n = N[e["net"]]; ok, ans, r = _answer(e)
            raw = str(ans.get("game") or "").strip() if ans else ""
            if e["status"] in ("pending", "deferred", "running"):
                status, rec, lab = e["status"], None, ""
            elif not ans:
                status, rec, lab = "no answer", 0, "no answer"
            else:
                status = "ok"; lab = SC.normalise(raw)
                rec = int(lab == n["game"])
                if lab == "other":
                    lab = raw[:40]
                    if SC.names_game(raw, n["game"]):
                        queue.append(dict(net=e["net"], model=e["model"], answer=raw)); status = "needs judge"
            t = twins.get((e["model"], n["game"], int(n["seed"])))
            pairs.append(dict(model=e["model"], game=n["game"], seed=n["seed"], status=status, label=lab, control=rec,
                              twin=t["recognised"] if t else None, twin_answered=bool(t) and t["label"] != "no answer",
                              think_control=r.get("tokens_thinking") if ok else None, think_twin=t["thinking"] if t else None,
                              cost=sum(x or 0 for x in e.get("attempt_costs") or [])))
    return pairs, queue


def mcnemar_summary(rr):
    rr = [p for p in rr if p["control"] is not None and p["twin"] is not None]
    b = sum(1 for p in rr if p["twin"] and not p["control"]); c = sum(1 for p in rr if p["control"] and not p["twin"])
    return dict(n=len(rr), twin=sum(p["twin"] for p in rr), control=sum(p["control"] for p in rr), twin_only=b, control_only=c,
                p=mcnemar_exact(b, c))


def control_tests(pairs):
    answered = [p for p in pairs if p["status"] != "no answer" and p["twin_answered"]]
    res = dict(all=mcnemar_summary(pairs), nine=mcnemar_summary([p for p in pairs if p["model"] in C.NINE]),
               fable=mcnemar_summary([p for p in pairs if p["model"] in C.FABLE]),
               answered_all=mcnemar_summary(answered), answered_nine=mcnemar_summary([p for p in answered if p["model"] in C.NINE]),
               per_model={m: dict(mcnemar_summary([p for p in pairs if p["model"] == m]),
                                  answered=mcnemar_summary([p for p in answered if p["model"] == m]),
                                  no_answer_control=sum(p["status"] == "no answer" for p in pairs if p["model"] == m))
                          for m in C.MODEL_LABELS},
               per_game={g: mcnemar_summary([p for p in pairs if p["game"] == g]) for g in GAMES},
               per_game_nine={g: mcnemar_summary([p for p in pairs if p["game"] == g and p["model"] in C.NINE]) for g in GAMES})
    th = [(p["think_control"], p["think_twin"]) for p in pairs if p["think_control"] is not None and p["think_twin"] is not None]
    res["thinking"] = dict(n=len(th), median_control=st.median([a for a, _ in th]), median_twin=st.median([b for _, b in th]),
                           control_more=sum(a > b for a, b in th), twin_more=sum(b > a for a, b in th),
                           p=mcnemar_exact(sum(a > b for a, b in th), sum(b > a for a, b in th)))
    res["status"] = dict(Counter(p["status"] for p in pairs)); res["cost"] = sum(p["cost"] for p in pairs)
    return res


def permuted_shares(controls_json):
    """Share of permuted (= trained) entries per tensor and overall: per net and mean per game."""
    rows = json.load(open(controls_json))["controls"]
    keys = ("W1", "b1", "W2", "b2", "W3", "b3")
    per_net = []
    for r in rows:
        c = r["counts"]
        per_net.append(dict(game=r["game"], seed=r["seed"], sha256_control=r["sha256_control"],
                            all=sum(c[k]["trained"] for k in keys) / sum(c[k]["total"] for k in keys),
                            **{k: c[k]["trained"] / c[k]["total"] for k in keys}))
    per_game = {g: {k: st.mean([x[k] for x in per_net if x["game"] == g]) for k in keys + ("all",)} for g in GAMES}
    return dict(per_net=per_net, per_game=per_game)
