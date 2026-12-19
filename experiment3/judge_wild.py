"""Grade stored WILD generations with the WILD judge (gpt-4o-mini, needs OPENAI_API_KEY) into <in>.judged.jsonl.
Usage: python judge_wild.py --wild-only results/*_cf.jsonl results/*_zsre.jsonl"""
import argparse, concurrent.futures as cf, json, os, sys, threading, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ke import wild as W  # noqa: E402

LOCK = threading.Lock()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+")
    ap.add_argument("--offline", action="store_true", help="use cached verdicts only, fail on a missing one")
    ap.add_argument("--wild-only", action="store_true", help="grade only facts with a WILD rephrase prompt")
    ap.add_argument("--cache", default=None, help="default: judge_cache.jsonl next to the first input")
    a = ap.parse_args()
    files = [f for f in a.files if not f.endswith(".judged.jsonl")]
    cache_path = a.cache or os.path.join(os.path.dirname(os.path.abspath(files[0])), "judge_cache.jsonl")
    cache = {}
    if os.path.exists(cache_path):
        for l in open(cache_path):
            r = json.loads(l); cache[(r["q"], r["t"], r["p"])] = r["score"]
    graded = lambda w: not (a.wild_only and not w.get("rephrase_prompt"))
    rows = {f: [json.loads(l) for l in open(f)] for f in files}
    todo = set()
    for rs in rows.values():
        for r in rs:
            w = r["wild"]
            for k in ("rewrite", "rephrase"):
                if graded(w) and w.get(f"{k}_prompt") and f"{k}_gen" in w:
                    key = (w[f"{k}_prompt"], w["target"], w[f"{k}_gen"])
                    if key not in cache:
                        todo.add(key)
    print(f"{len(todo)} judge calls", flush=True)
    if todo and a.offline:
        sys.exit(f"--offline: {len(todo)} verdicts missing from {cache_path}")
    key_api = os.environ.get("OPENAI_API_KEY")

    def grade(key):
        for attempt in range(5):
            try:
                s = W.judge(key[0], key[1], key[2], key_api)
                break
            except Exception:  # rate limit / network: retry
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        with LOCK:
            cache[key] = s
            with open(cache_path, "a") as fh:
                fh.write(json.dumps(dict(q=key[0], t=key[1], p=key[2], score=s, judge="gpt-4o-mini")) + "\n")
        return s

    with cf.ThreadPoolExecutor(4) as ex:
        list(ex.map(grade, sorted(todo)))
    for f, rs in rows.items():
        out = f[:-len(".jsonl")] + ".judged.jsonl"
        with open(out, "w") as fh:
            for r in rs:
                w = r["wild"]
                for k in ("rewrite", "rephrase"):
                    if graded(w) and w.get(f"{k}_prompt") and f"{k}_gen" in w:
                        w[f"{k}_acc"] = cache[(w[f"{k}_prompt"], w["target"], w[f"{k}_gen"])]
                fh.write(json.dumps(r) + "\n")
        print("wrote", out, len(rs), flush=True)


if __name__ == "__main__":
    main()
