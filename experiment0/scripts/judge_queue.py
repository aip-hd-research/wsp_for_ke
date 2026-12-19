"""Blinded free-text adjudication of the main runs: prepare the queue for three judges, merge their verdicts.
Usage: python scripts/judge_queue.py --work <WORK> {prepare|merge}"""
import argparse, csv, json, os, random, shutil

import _setup  # noqa: F401
from wsr import config as C
from wsr.paths import Paths, add_work_arg
from wsr.reading import PROMPTS

REFERENCE = {"pacman_hunt": "pacman-hunt", "pong_avoid": "pong-avoid", "breakout_avoid": "breakout-avoid", "freeway_seek": "freeway-seek"}


def prepare(manifest, out):
    if os.path.exists(os.path.join(out, "key.csv")):
        raise SystemExit("queue exists; not overwritten")
    os.makedirs(out, exist_ok=True)
    m = json.load(open(manifest)); N = m["networks"]; items, noans = [], []
    for e in m["entries"]:
        n = N[e["net"]]
        if n["condition"] not in ("variant", "twin") or e["model"] not in C.MODEL_LABELS:
            continue
        r = e.get("result") or {}
        if not (e["status"] == "done" and r.get("outcome") == "ok"):
            continue
        ans = r.get("answer") if isinstance(r.get("answer"), dict) else None
        if not ans or not (str(ans.get("game") or "").strip() or str(ans.get("reasoning") or "").strip()):
            noans.append((e["net"], e["model"], n["condition"])); continue
        items.append(dict(net=e["net"], model=e["model"], condition=n["condition"], variant=n["variant"], rank=n["rank"],
                          game=str(ans.get("game") or ""), reasoning=str(ans.get("reasoning") or "")))
    rng = random.Random(C.JUDGE_SEED); rng.shuffle(items)
    ids = set()
    for it in items:
        while True:
            i = "a%06x" % rng.randrange(16 ** 6)
            if i not in ids:
                ids.add(i); it["item_id"] = i; break
    k = (len(items) + C.JUDGE_PARTS - 1) // C.JUDGE_PARTS
    for p in range(C.JUDGE_PARTS):
        with open(os.path.join(out, f"queue_part{p + 1}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["item_id", "reference", "game", "reasoning"])
            for it in items[p * k:(p + 1) * k]:
                w.writerow([it["item_id"], REFERENCE[it["variant"]], it["game"], it["reasoning"]])
    with open(os.path.join(out, "key.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["item_id", "net", "model", "condition", "variant", "rank"])
        for it in items:
            w.writerow([it["item_id"], it["net"], it["model"], it["condition"], it["variant"], it["rank"]])
        for net, mo, c in noans:
            w.writerow(["NOANSWER", net, mo, c, N[net]["variant"], N[net]["rank"]])
    for fn in ("judge_task.txt", "judge_rule.txt", "judge_references.txt"):
        shutil.copy(os.path.join(PROMPTS, fn), out)
    print(f"{len(items)} items queued in {C.JUDGE_PARTS} parts, {len(noans)} without a parsable answer")


def read(fn):
    return list(csv.DictReader(open(fn))) if os.path.exists(fn) else []


def merge(out, key_csv=None, raw_pattern=None, check_csv=None, out_csv=None):
    keyrows = read(key_csv or os.path.join(out, "key.csv"))
    key = {r["item_id"]: r for r in keyrows if r["item_id"] != "NOANSWER"}
    noans = [r for r in keyrows if r["item_id"] == "NOANSWER"]
    judge = {r["item_id"]: r for p in range(1, C.JUDGE_PARTS + 1)
             for r in read((raw_pattern or os.path.join(out, "judge_raw_part{}.csv")).format(p))}
    check = {r["item_id"]: r for r in read(check_csv or os.path.join(out, "check.csv"))}
    assert set(judge) == set(key), (len(judge), len(key))
    rows = []
    for i, k in key.items():
        j = judge[i]; c = check.get(i)
        final = c["category"] if c else j["category"]
        assert j["category"] in C.JUDGE_CATEGORIES and final in C.JUDGE_CATEGORIES, (i, j["category"], final)
        rows.append(dict(item_id=i, model=k["model"], condition=k["condition"], variant=k["variant"], rank=int(k["rank"]),
                         judge=j["category"], final=final, changed=int(final != j["category"])))
    for r in noans:
        rows.append(dict(item_id="", model=r["model"], condition=r["condition"], variant=r["variant"], rank=int(r["rank"]),
                         judge="no answer", final="no answer", changed=0))
    with open(out_csv or os.path.join(out, "adjudications.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(key)} judged items, {sum(r['changed'] for r in rows)} changed by the check, {len(noans)} without answer")


def main():
    ap = argparse.ArgumentParser(); add_work_arg(ap)
    ap.add_argument("cmd", choices=["prepare", "merge"])
    ap.add_argument("--manifest", help="main manifest (default: <WORK>/reading/main/manifest.json)")
    a = ap.parse_args(); W = Paths(a.work)
    if a.cmd == "prepare":
        prepare(a.manifest or os.path.join(W.reading, "main", "manifest.json"), W.judge)
    else:
        merge(W.judge)


if __name__ == "__main__":
    main()
