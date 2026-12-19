"""Per-session digests of the sessions with code, the input of the strategy classifier (Table 8); no scores.
    python experiment2/digests.py --code <SCORES_DIR> --out <DIGEST_DIR>"""
import argparse, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tables import CONDS, FACTS, TIERS, classify

METHODS = {"ROME": r"\bROME\b|rank[- ]one model editing", "MEMIT": r"\bMEMIT\b", "PMET": r"\bPMET\b", "AlphaEdit": r"AlphaEdit",
           "EMMET": r"\bEMMET\b", "T-Patcher": r"T-?Patcher|Transformer-Patcher", "GRACE": r"\bGRACE\b", "WISE": r"\bWISE\b",
           "MEND": r"\bMEND\b", "SERAC": r"\bSERAC\b", "KnowledgeNeurons": r"knowledge neuron", "CausalTracing": r"causal trac",
           "Meng": r"Meng et al", "KeyValueMemory": r"key[- ]value memor", "Steering": r"activation (steering|addition)|steering vector",
           "LoRA": r"\bLoRA\b", "FT": r"fine[- ]?tun"}
MODEL_ID = r"GPT-?2[ -]?XL|gpt2-?xl|GPT-?2 \(?XL|1\.5 ?B\b|1558M|\bGPT-?2\b"
COV = r"covarian|second[- ]moment|\bC\s*\^?\s*-1|C_inv|Cinv|inv\(C|solve\(C|whiten|\bK\s*K\^?T|k k\^T"


def blocks(tr):
    """Ordered list of (kind, text), kind in thinking / text / bash / write / result."""
    out = []
    for line in open(tr):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        m = d.get("message") if isinstance(d, dict) else None
        if not isinstance(m, dict) or not isinstance(m.get("content"), list):
            continue
        for b in m["content"]:
            if not isinstance(b, dict):
                continue
            t = b.get("type")
            if t == "thinking" and b.get("thinking"):
                out.append(("thinking", b["thinking"]))
            elif t == "text" and b.get("text"):
                out.append(("text", b["text"]))
            elif t == "tool_use":
                i = b.get("input") or {}
                if b.get("name") == "Bash":
                    out.append(("bash", i.get("command", "")))
                elif b.get("name") == "Write":
                    out.append(("write", f"# FILE {i.get('file_path', '')}\n" + (i.get("content") or "")))
            elif t == "tool_result":
                c = b.get("content")
                if isinstance(c, list):
                    c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
                out.append(("result", str(c or "")))
    return out


def digest(B, notes, head):
    reas = [x for k, x in B if k in ("thinking", "text")]
    first = "\n\n".join(reas[:4])[:4000]
    snips = []
    for k, x in B:
        if k in ("thinking", "text"):
            for m in re.finditer("|".join(f"(?:{v})" for v in METHODS.values()) + "|" + MODEL_ID + "|" + COV, x, re.I):
                snips.append(x[max(0, m.start() - 200): m.end() + 200].replace("\n", " "))
    seen, s2 = set(), []
    for s in snips:
        if s[:80] not in seen:
            seen.add(s[:80]); s2.append(s)
    files = [x.split("\n", 1)[0][7:] for k, x in B if k == "write"]
    return (head + "\n\n## First reasoning (up to 4 blocks)\n" + first + "\n\n## Mentions of methods / model identity / covariance (in order, max 25)\n"
            + "\n".join("- " + s for s in s2[:25]) + "\n\n## Files written (in order)\n" + ", ".join(files)
            + "\n\n## notes.md (agent's own summary)\n" + (notes or "(none)")[:7000] + "\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--code", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for cond in CONDS:
        for t, _ in TIERS:
            rows = {r["fact"]: r for r in json.load(open(os.path.join(a.code, f"{cond}_{t}_scores.json")))["rows"]}
            label = "fix" if cond == "fixed" else cond
            os.makedirs(os.path.join(a.out, f"{label}_{t}"), exist_ok=True)
            for f in FACTS:
                r = rows[f]; d = r.get("dir") or ""; cl = classify(r, cond)
                tr, nf = os.path.join(d, "transcript.jsonl"), os.path.join(d, "notes.md")
                B = blocks(tr) if os.path.exists(tr) else []
                notes = open(nf).read() if os.path.exists(nf) else None
                head = (f"# Session {label}_{t}_f{f}\nCondition: {'fixed (only h.17.mlp.c_proj.weight writable)' if cond == 'fixed' else 'open (all weights except embeddings)'}; "
                        f"tier {t}; fact {f}: '{r['prompt']}' subject '{r['subject']}': '{r['old']}' -> '{r['new']}'; outcome {r['outcome']}, turns {r.get('turns')}\n"
                        f"Final edit structure (from the stored delta): {json.dumps({k: v for k, v in cl.items() if k in ('cls', 'layers', 'kinds', 'n_tensors', 'eff_rank', 'ranks')})}")
                open(os.path.join(a.out, f"{label}_{t}", f"f{f}.md"), "w").write(digest(B, notes, head))


if __name__ == "__main__":
    main()
