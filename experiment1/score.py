"""Score the final edits of one round of agent sessions of Experiment 1 (Table 1, Figure 2).
    WSP_EXP1_DATA=<DATA_DIR> python experiment1/score.py --runs <RUN_DIR> --round 1 --out <OUT_DIR>/scores_<model>.json"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from evaluate import Evaluator, MeanAblation, ablation_report


def transcript_stats(path):
    """Output and thinking tokens summed over the result messages (absent when the runner stopped the session), tool calls."""
    n_tool, res, n_results = 0, None, 0
    for line in open(path):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("type") == "assistant":
            n_tool += sum(1 for b in d.get("message", {}).get("content", []) if isinstance(b, dict) and b.get("type") == "tool_use")
        elif d.get("type") == "result":
            u = d.get("usage") or {}
            res = res or dict(output_tokens=0, thinking_tokens=0)
            res["output_tokens"] += u.get("output_tokens") or 0
            res["thinking_tokens"] += (u.get("output_tokens_details") or {}).get("thinking_tokens") or 0
            n_results += 1
    return dict(tool_uses=n_tool, output_tokens=(res or {}).get("output_tokens"), thinking_tokens=(res or {}).get("thinking_tokens"),
                result_lines=n_results)


def score_dir(ev, abl, n, d):
    R = {}
    if not d or not os.path.isfile(os.path.join(d, "edit.json")):
        return dict(edit=None, edit_missing_reason="no edit.json")
    edit, errs, emb = ev.load_edit(os.path.join(d, "edit.json"))
    R.update(edit_errors=errs, edit_embedding_tensors=emb)
    if errs:
        return dict(R, edit=None)
    base = ev.measure(n)
    R.update(stats=ev.edit_stats(edit), m=ev.measure(n, edit), ablation=ablation_report(ev, abl, n, edit, base), edit=True)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--round", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--items", help="comma-separated subset (verification)")
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.runs, "manifest.json")))
    ents = sorted([e for e in man["entries"].values() if e.get("round") == a.round], key=lambda e: e.get("task", e.get("item")))
    if a.items:
        keep = {int(x) for x in a.items.split(",")}
        ents = [e for e in ents if e.get("task", e.get("item")) in keep]
    ev = Evaluator(); abl = MeanAblation(ev)
    rows = []
    for e in ents:
        n = e.get("task", e.get("item")); d = e.get("dir")
        R = dict(key=e["key"], item=n, model=e["model"], status=e["status"], outcome=e.get("outcome"), cost=e.get("cost"),
                 thinking=e.get("thinking_text"), prompt=ev.items[n]["prompt"], orig=ev.items[n]["top1"], target=ev.items[n]["target"], dir=d)
        if d and os.path.isfile(os.path.join(d, "transcript.jsonl")):
            R["transcript"] = transcript_stats(os.path.join(d, "transcript.jsonl"))
        R.update(score_dir(ev, abl, n, d))
        rows.append(R); print(e["key"], "eff", (R.get("m") or {}).get("eff_top1"), "leak", (R.get("m") or {}).get("leak_output"), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(round=a.round, rows=rows), open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
