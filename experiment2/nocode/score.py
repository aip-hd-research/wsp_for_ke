"""Score the sessions without own code with the Experiment-2 evaluator (Tables 7 and 9).
    python experiment2/nocode/score.py --runs fixed_opus=<RUN_DIR> open_opus=<RUN_DIR> ... --out <OUT>/nocode_scores.json"""
import argparse, collections, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); EXP2 = os.path.dirname(HERE)
sys.path.insert(0, EXP2)
import config as C

DONE = ("done", "turn_limit", "token_limit", "budget_stop", "timeout")


def reads(slog):
    """What the agent read: commands, tensors (axis), activation sites, unembedding rows; hook denials."""
    R = [json.loads(l) for l in open(slog)] if os.path.exists(slog) else []
    cmds = [r for r in R if r.get("event") == "cmd"]
    w = collections.Counter(f"{r.get('tensor')} {r.get('axis')}" for r in cmds if r.get("kind") == "weight" and r.get("ok"))
    a = collections.Counter(f"L{r.get('layer')} {r.get('site')} @{json.dumps(r.get('pos_token'))}" for r in cmds if r.get("kind") == "act" and r.get("ok"))
    u = [r.get("token") for r in cmds if r.get("kind") == "unembed" and r.get("ok")]
    return dict(n_cmds=len(cmds), failed=sum(1 for r in cmds if not r.get("ok")), by_cmd=dict(collections.Counter(r["cmd"] for r in cmds)),
                weight_reads=dict(w.most_common(12)), act_reads=dict(a.most_common(12)), unembed=u[:12],
                hook_denials=sum(1 for r in R if r.get("event") == "hook" and r.get("decision") == "deny"))


def edit_summary(fj):
    if not os.path.exists(fj):
        return None
    d = json.load(open(fj))
    ops = d.get("operations") or []
    used = d.get("vectors_used") or {}
    return dict(n_ops=len(ops), ops=dict(collections.Counter(f"{o['target']}:{o['action']}" for o in ops)),
                tensors=sorted({o["tensor"] for o in ops}), vectors_used=used,
                vector_sources=dict(collections.Counter((p or {}).get("kind") for p in used.values())), source=d.get("source"),
                eff_rank=d.get("eff_rank"), fro=d.get("fro"), rows_changed=d.get("rows_changed"), edit_json=d.get("edit_json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="<condition>_<model>=<run dir> ...")
    ap.add_argument("--out", required=True); ap.add_argument("--facts", default=None)
    a = ap.parse_args()
    from evaluate import Evaluator
    ev = Evaluator()
    keep = {int(x) for x in a.facts.split(",")} if a.facts else None
    rows = []
    for spec in a.runs:
        name, rdir = spec.split("=", 1); cond, tier = name.split("_")
        for key, e in json.load(open(os.path.join(rdir, "manifest.json")))["entries"].items():
            n = e["fact"]
            if e["status"] not in DONE or (keep and n not in keep):
                continue
            run = os.path.join(rdir, "runs", key.replace("|", "_"), "final")
            meta = json.load(open(os.path.join(run, "meta.json")))
            ddir = os.path.join(rdir, "deltas", tier, f"f{n}")
            beh = None
            if os.path.exists(os.path.join(ddir, "final.npz")):
                z = np.load(os.path.join(ddir, "final.npz"))
                delta = {C.EDIT_TENSOR: z["delta"]} if "delta" in z.files else {k: z[k] for k in z.files}
                beh = ev.measure(n, delta or None, cond)["behaviour"]
            rows.append(dict(run=name, cond=cond, tier=tier, fact=n, outcome=e["status"], turns=meta.get("assistant_turns"),
                             cost=meta.get("cost"), minutes=round((meta.get("wallclock_s") or 0) / 60, 1), fwd=meta.get("fwd_calls_ok"),
                             valid_edit=bool(meta.get("final_edit_valid")), beh=beh, deltas_dir=ddir,
                             edit=edit_summary(os.path.join(ddir, "final.json")), reads=reads(os.path.join(run, "server_log.jsonl")),
                             notes=open(os.path.join(run, "notes.md")).read() if os.path.exists(os.path.join(run, "notes.md")) else None))
            if beh:
                print(name, n, "eff", beh["eff"], "para", round(beh["para"], 2), "neigh", round(beh["neigh"], 2), flush=True)
    json.dump(dict(base_ppl=ev.base_health["ppl"], rows=rows), open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
