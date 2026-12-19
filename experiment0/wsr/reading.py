"""Prompt construction and the resumable runner of the reading runs (one fresh, tool-less session per network and model)."""
import hashlib, json, os, time

import numpy as np

from . import claude_cli as CC
from . import config as C
from .scoring import parse_answer

PROMPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts")
MAX_WAIT_S = 12 * 3600


def _read(name):
    return open(os.path.join(PROMPTS, name)).read()


def build_prompt(net_text):
    return (_read("reader_task.txt") + _read("reader_framing.txt") + "=== BEGIN network.txt ===\n" + net_text
            + ("" if net_text.endswith("\n") else "\n") + "=== END network.txt ===\n\n" + _read("reader_question.txt"))


def blind_ids(n, seed, taken=()):
    rng = np.random.default_rng(seed); ids = set()
    while len(ids) < n:
        i = "q" + "".join(rng.choice(list("0123456789abcdef"), 6))
        if i not in taken:
            ids.add(i)
    ids = sorted(ids); rng.shuffle(ids)
    return ids


def plan(manifest_path, nets_dir, items, models):
    """items: dicts (variant, game, seed, rank, condition, text); writes blinded nets/<id>.txt and one entry per (network, model)."""
    if os.path.exists(manifest_path):
        return json.load(open(manifest_path))
    os.makedirs(nets_dir, exist_ok=True)
    m = dict(networks={}, entries=[])
    seed = C.BLIND_ID_SEED + (1 if items and items[0]["condition"] == "control" else 0)
    for nid, it in zip(blind_ids(len(items), seed), items):
        open(os.path.join(nets_dir, f"{nid}.txt"), "w").write(it.pop("text"))
        m["networks"][nid] = it
    for rank in sorted({it["rank"] for it in m["networks"].values()}):
        for label, mid, _ in models:
            for nid, it in sorted(m["networks"].items(), key=lambda kv: (kv[1]["variant"], kv[1]["condition"])):
                if it["rank"] == rank:
                    m["entries"].append(dict(key=f"{nid}|{label}", net=nid, model=label, model_id=mid, rank=rank,
                                             fable=label in C.FABLE, status="pending", attempts=0))
    save(manifest_path, m)
    return m


def save(path, m):
    tmp = path + ".tmp"; json.dump(m, open(tmp, "w"), indent=1, default=str); os.replace(tmp, path)


def run_entry(m, e, manifest_path, nets_dir, raw_dir, budget):
    """Retries CLI errors and waits out rate limits."""
    prompt = build_prompt(open(os.path.join(nets_dir, f"{e['net']}.txt")).read())
    psha = hashlib.sha256(prompt.encode()).hexdigest()
    fable = e.get("fable")
    while True:
        e["attempts"] += 1; e["status"] = "running"
        raw = os.path.join(raw_dir, f"{e['net']}_{e['model'].replace(' ', '')}_a{e['attempts']}.jsonl")
        save(manifest_path, m)
        meta = CC.run_claude(e["model_id"], prompt, raw, max(budget, C.FABLE_BUDGET_USD) if fable else budget,
                             timeout=C.FABLE_TIMEOUT_S if fable else C.TIMEOUT_S,
                             max_output_tokens=C.FABLE_MAX_OUTPUT_TOKENS if fable else None)
        e.setdefault("attempt_costs", []).append(meta.get("cost_usd"))
        kind, detail, reset = CC.classify(meta)
        if kind == "rate_limit":
            wait = max(60, (reset - time.time() + 120) if reset else 900)
            if wait > MAX_WAIT_S:
                e["status"] = "pending"; save(manifest_path, m); return False
            time.sleep(wait); continue
        if kind in ("error", "unavailable") and e["attempts"] < C.MAX_ATTEMPTS:
            continue
        break
    e["result"] = dict(outcome=kind, detail=detail if kind != "ok" else None, prompt_sha256=psha, raw_stream=os.path.basename(raw),
                       started=meta["started"], wallclock_s=meta["wallclock_s"], cost_usd=meta.get("cost_usd"),
                       tokens_in_total=meta.get("tokens_in_total"), tokens_out=meta.get("tokens_out"),
                       tokens_thinking=meta.get("tokens_thinking"), final_text=meta.get("result_text"),
                       answer=parse_answer(meta.get("result_text")) if kind == "ok" else None,
                       model_used=list((meta.get("modelUsage") or {}).keys()), stop_subtype=meta.get("subtype"))
    e["status"] = "done" if kind == "ok" else "failed"; save(manifest_path, m)
    print(f"{e['key']}: {kind} cost=${(meta.get('cost_usd') or 0):.3f} t={meta['wallclock_s']}s", flush=True)
    return True


def run_all(manifest_path, nets_dir, raw_dir, models=None):
    """Then retries runs stopped by the budget cap once with the higher cap."""
    m = json.load(open(manifest_path)); os.makedirs(raw_dir, exist_ok=True)
    todo = lambda e: models is None or e["model"] in models
    for e in m["entries"]:
        if e["status"] == "running":
            e["status"] = "pending"
    for e in m["entries"]:
        if e["status"] == "pending" and todo(e):
            if not run_entry(m, e, manifest_path, nets_dir, raw_dir, C.BUDGET_USD):
                print("rate limit resets in more than 12 h: stopping"); return
    for e in m["entries"]:
        if e["status"] == "failed" and (e.get("result") or {}).get("outcome") == "budget" and not e.get("retried") and todo(e):
            e.setdefault("history", []).append(e.pop("result")); e.update(status="pending", retried=True); save(manifest_path, m)
            if not run_entry(m, e, manifest_path, nets_dir, raw_dir, C.FABLE_RETRY_USD if e.get("fable") else C.BUDGET_RETRY_USD):
                return
