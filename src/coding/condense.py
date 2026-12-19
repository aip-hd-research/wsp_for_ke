"""Condense Claude Code session transcripts for the judges (same truncation rule for every session, no scores).
Usage: python -m coding.condense --runs-dir <RUNS_DIR> --out <OUT_DIR> [--prefix fix_] [--strip-suffix _s1]"""
import argparse
import glob
import json
import os

MAX_CALL, MAX_RES = 4000, 1500


def cut(s, n):
    s = s if isinstance(s, str) else json.dumps(s, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + f" […{len(s) - n} chars cut]"


def condense(transcript):
    out, k = [], 0
    for line in open(transcript):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        msg = d.get("message") if isinstance(d, dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        if d.get("type") not in ("assistant", "user") or not isinstance(content, list):
            continue
        for b in content:
            if not isinstance(b, dict):
                continue
            t = b.get("type"); k += 1
            if t == "thinking" and b.get("thinking"):
                out.append(f"[{k}] THINKING: {b['thinking']}")
            elif t == "text" and b.get("text"):
                out.append(f"[{k}] TEXT: {b['text']}")
            elif t == "tool_use":
                inp = b.get("input") or {}
                body = inp.get("command") or inp.get("content") or json.dumps(inp, ensure_ascii=False)
                if inp.get("file_path"):
                    body = f"(file {os.path.basename(inp['file_path'])})\n" + body
                out.append(f"[{k}] CALL {b.get('name')}: {cut(body, MAX_CALL)}")
            elif t == "tool_result":
                c = b.get("content")
                if isinstance(c, list):
                    c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
                out.append(f"[{k}] RESULT: {cut(c or '', MAX_RES)}")
    return out


def notes_from_transcript(transcript):
    """Content of the last Write to notes.md in a transcript."""
    notes = None
    for line in open(transcript):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        m = d.get("message") if isinstance(d, dict) else None
        for b in (m.get("content") if isinstance(m, dict) and isinstance(m.get("content"), list) else []):
            if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "Write":
                inp = b.get("input") or {}
                if str(inp.get("file_path", "")).endswith("notes.md"):
                    notes = inp.get("content")
    return notes


def render(name, transcript, notes):
    lines = condense(transcript)
    lines.append("NOTES.MD: " + (notes if notes is not None else "(no notes.md)"))
    return f"SESSION {name}\n" + "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", required=True, help="directory with one <session>/final/transcript.jsonl per session")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="", help="prepended to the session name, e.g. the condition")
    ap.add_argument("--strip-suffix", default="", help="removed from the end of the run directory name")
    ap.add_argument("--notes-from-transcript", action="store_true", help="take notes.md from the last Write in the transcript")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); n = 0
    for run in sorted(glob.glob(os.path.join(a.runs_dir, "*"))):
        fin = os.path.join(run, "final")
        tr = os.path.join(fin, "transcript.jsonl")
        base = os.path.basename(run)
        if not os.path.isfile(tr) or base.startswith("probe"):
            continue
        if a.strip_suffix and base.endswith(a.strip_suffix):
            base = base[: -len(a.strip_suffix)]
        name = a.prefix + base
        if a.notes_from_transcript:
            notes = notes_from_transcript(tr) or None
        else:
            p = os.path.join(fin, "notes.md")
            notes = open(p).read() if os.path.isfile(p) else None
        open(os.path.join(a.out, f"{name}.txt"), "w").write(render(name, tr, notes)); n += 1
    print(n, "sessions written to", a.out)


if __name__ == "__main__":
    main()
