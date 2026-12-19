"""Score one Experiment-2 run with code; rows without a valid final edit get edit = None (efficacy failures).
    WSP_EXP2_CONDITION=fixed python experiment2/score.py --runs <RUN_DIR> --out <OUT>/fixed_opus_scores.json [--round 1] [--facts 1,2,3]"""
import argparse, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config as C
from edit_format import load_edit
from evaluate import Evaluator


def transcript_stats(path):
    """Output tokens from the result line(s), cache reads per message, tool calls."""
    usage, n_tool, res, n_results = {}, 0, None, 0
    for line in open(path):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("type") == "assistant":
            msg = d.get("message", {})
            if msg.get("usage") and msg.get("model") != "<synthetic>":
                usage[msg.get("id")] = msg["usage"]
            n_tool += sum(1 for b in msg.get("content", []) if isinstance(b, dict) and b.get("type") == "tool_use")
        if d.get("type") == "result":
            u = d.get("usage") or {}
            res = res or dict(output_tokens=0, thinking_tokens=0)
            res["output_tokens"] += u.get("output_tokens") or 0
            res["thinking_tokens"] += (u.get("output_tokens_details") or {}).get("thinking_tokens") or 0
            n_results += 1
    tot = lambda k: int(sum((u.get(k) or 0) for u in usage.values()))
    return dict(api_messages=len(usage), tool_uses=n_tool, output_tokens=(res or {}).get("output_tokens"),
                thinking_tokens=(res or {}).get("thinking_tokens"), cache_read=tot("cache_read_input_tokens"),
                cache_write=tot("cache_creation_input_tokens"), input_tokens=tot("input_tokens"), result_lines=n_results)


def delta_overview(ddir):
    rows = []
    for f in sorted(glob.glob(os.path.join(ddir, "*.json"))):
        if os.path.basename(f) == "session.json" or f.endswith("_invalid.json"):
            continue
        r = json.load(open(f))
        rows.append(dict(step=r["step"], source=r["source"], nnz=r["nnz"], nnz_frac=r["nnz_frac"], rows=r["rows_changed"],
                         cols=r["cols_changed"], fro=r["fro"], eff_rank=r["eff_rank"], s1_energy=r["s1_energy"], bytes=r["file_bytes"],
                         transcript_line=(r.get("transcript_ref") or {}).get("transcript_line")))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="run directory of run_sessions.py (manifest.json)")
    ap.add_argument("--out", required=True); ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--facts", default=None, help="comma-separated subset (default: all)")
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.runs, "manifest.json")))
    fact_of = lambda e: e.get("task", e.get("fact"))
    ents = sorted([e for e in man["entries"].values() if e.get("round") == a.round], key=fact_of)
    if a.facts:
        keep = {int(x) for x in a.facts.split(",")}; ents = [e for e in ents if fact_of(e) in keep]
    ev = Evaluator()
    base, rows = {}, []
    for e in ents:
        n = fact_of(e); f = ev.facts[n]; d = e.get("dir")
        ddir = e.get("deltas_dir") or os.path.join(a.runs, "deltas", e["key"].split("|")[0], f"f{n}")
        base[n] = ev.measure(n)["behaviour"]
        R = dict(key=e["key"], fact=n, model=e["model"], status=e["status"], outcome=e.get("outcome"), cost=e.get("cost"),
                 wallclock_s=e.get("wallclock_s"), turns=e.get("assistant_turns"), fwd_calls_ok=e.get("fwd_calls_ok"),
                 subject=f["subject"], prompt=f["prompt"], old=f["old"], new=f["new"], dir=d, deltas_dir=ddir)
        if d and os.path.isfile(os.path.join(d, "transcript.jsonl")):
            R["transcript"] = transcript_stats(os.path.join(d, "transcript.jsonl"))
        R["deltas"] = delta_overview(ddir) if os.path.isdir(ddir) else []
        delta, errs = load_edit(os.path.join(ddir, "final.npz"), C.CONDITION, ev.shapes)
        R["edit"] = delta is not None
        if errs:
            R["edit_errors"] = errs
        if delta is not None:
            R["m"] = ev.measure(n, delta, C.CONDITION)
            b = R["m"]["behaviour"]
            print(e["key"], "eff", b["eff"], "para", b["para"], "neigh", b["neigh"], "dPPL", round(b["ppl_increase"], 4), flush=True)
        rows.append(R)
    out = dict(round=a.round, condition=C.CONDITION, base_health=dict(ppl=ev.base_health["ppl"]), base=base, rows=rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
