"""RippleEdits relation specificity for single edits, with the stored benchmark answers (popular split, 653 entries).
Usage: python run_ripple.py --method Writer --out Writer_popular.jsonl"""
import argparse, json, os, random, re, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ke import common, config as C  # noqa: E402
from ke.methods import get_method  # noqa: E402


def relation_templates():
    src = open(os.path.join(C.RIPPLE, "src", "relation.py")).read()
    return {m.group(1): (m.group(2), m.group(3)) for m in re.finditer(r"^\s+([A-Z_]+) = \('(P\d+)', '([^']*<subject>[^']*)'", src, re.M)}


def to_record(i, ex, rels):
    e = ex["edit"]; rel = e["relation"]
    if rel not in rels:
        return None
    pid, tmpl = rels[rel]; pre, suf = tmpl.split("<subject>")
    p = e["prompt"].strip()
    if not p.startswith(pre) or suf not in p[len(pre):]:
        return None
    k = p.index(suf, len(pre)); subj = p[len(pre):k]; tnew = p[k + len(suf):].strip().rstrip(".").strip()
    of = e.get("original_fact") or {}; ttrue = None
    if of.get("prompt", "").startswith(pre + subj + suf):
        ttrue = of["prompt"][len(pre + subj + suf):].strip().rstrip(".").strip() or None
    if not subj or not tnew:
        return None
    tests = [q for t in ex.get("Relation_Specificity", []) for q in t["test_queries"]]
    return dict(case_id=900000 + i, requested_rewrite=dict(prompt=pre + "{}" + suf, subject=subj, relation_id=pid,
                target_new=dict(str=tnew), target_true=dict(str=ttrue or "")),
                paraphrase_prompts=[], neighborhood_prompts=[], attribute_prompts=[], generation_prompts=[],
                ripple_rs=tests, ripple_edit_query=pre + subj + suf)


def load_records(split="popular", n=None, seed=C.RIPPLE_SEED):
    rels = relation_templates()
    data = json.load(open(os.path.join(C.RIPPLE, "data", "benchmark", f"{split}.json")))
    recs = [r for r in (to_record(i, ex, rels) for i, ex in enumerate(data)) if r and r["ripple_rs"]]
    return random.Random(seed).sample(recs, min(n or len(recs), len(recs)))


@torch.no_grad()
def generate(model, tok, prompts, n_new=20, bs=16):
    out = []
    for j in range(0, len(prompts), bs):
        enc = tok(prompts[j:j + bs], return_tensors="pt", padding=True).to("cuda")
        g = model.generate(**enc, max_new_tokens=n_new, do_sample=False, pad_token_id=tok.eos_token_id)
        out += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return out


@torch.no_grad()
def probe(model, tok, prompts, golds):
    """Per prompt: next-token log-probs and teacher-forced mean log p of ' ' + gold answer."""
    lps, nll = [], []
    for p, g in zip(prompts, golds):
        ids = tok(p)["input_ids"]; tg = tok(" " + g)["input_ids"]
        lp = model(torch.tensor([ids + tg], device="cuda")).logits[0].float().log_softmax(-1)
        lps.append(lp[len(ids) - 1].cpu())
        nll.append(float(lp[len(ids) - 1:len(ids) - 1 + len(tg)].gather(-1, torch.tensor(tg, device="cuda")[:, None]).mean()))
    return lps, nll


def passes(gen, answers):
    g = gen.lower()
    return all(any(v.lower() in g for v in [a["value"]] + a.get("aliases", []) if v) for a in answers)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--method", required=True); ap.add_argument("--split", default="popular")
    ap.add_argument("--n", type=int, default=None); ap.add_argument("--hp", default="{}"); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=C.RIPPLE_SEED)
    a = ap.parse_args()
    model, tok = common.load_model(); tok.padding_side = "left"
    recs = load_records(a.split, a.n, a.seed)
    done = {json.loads(l)["case_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    meth = get_method(a.method, model, tok, json.loads(a.hp))
    for rec in recs:
        if rec["case_id"] in done:
            continue
        tests = rec["ripple_rs"]; prompts = [q["prompt"] for q in tests]
        pre = generate(model, tok, prompts)
        keep = [k for k, (q, g) in enumerate(zip(tests, pre)) if passes(g, q["answers"])]
        tnew = rec["requested_rewrite"]["target_new"]["str"]
        pre_edit = generate(model, tok, [rec["ripple_edit_query"]])[0]
        golds = [q["answers"][0]["value"] for q in tests]
        lp0, g0 = probe(model, tok, prompts, golds)
        guard = common.WeightGuard(model, meth.touched)
        torch.manual_seed(a.seed + rec["case_id"])
        tok.padding_side = "right"                                    # the editing code expects right padding
        torch.cuda.synchronize(); t0 = time.time(); meth.apply(rec); torch.cuda.synchronize(); t_edit = time.time() - t0
        tok.padding_side = "left"
        post_edit = generate(model, tok, [rec["ripple_edit_query"]])[0]
        post = generate(model, tok, [prompts[k] for k in keep]) if keep else []
        lp1, g1 = probe(model, tok, prompts, golds)
        guard.restore()
        ok = [passes(g, tests[k]["answers"]) for k, g in zip(keep, post)]
        row = dict(case_id=rec["case_id"], method=a.method, split=a.split, subject=rec["requested_rewrite"]["subject"],
                   relation=rec["requested_rewrite"]["relation_id"], target_new=tnew, t_edit=round(t_edit, 2),
                   n_tests=len(tests), n_kept=len(keep), edit_success=tnew.lower() in post_edit.lower(),
                   edit_known_before=tnew.lower() in pre_edit.lower(), rs=(sum(ok) / len(ok)) if ok else None,
                   rs_rel=[tests[k]["relation"] for k in keep], rs_ok=ok, edit_gen=post_edit[:80],
                   all_rel=[q["relation"] for q in tests], dlogp_gold=[b - a for a, b in zip(g0, g1)],
                   kl=[float((a.exp() * (a - b)).sum()) for a, b in zip(lp0, lp1)],
                   top1_kept=[int(a.argmax() == b.argmax()) for a, b in zip(lp0, lp1)])
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row[k] for k in ("case_id", "n_kept", "edit_success", "rs")}), flush=True)


if __name__ == "__main__":
    main()
