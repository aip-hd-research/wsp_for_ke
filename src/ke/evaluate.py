"""Evaluation, identical for every method: AlphaEdit standard measures (ES / PS / NS, zsRE accuracy) plus the extra
tests (Mention, CF+, KL on other relations, essence and unrelated prompts; base values measured before each edit)."""
import random
import numpy as np, torch
import torch.nn.functional as F
from .common import thirdparty
from . import data as D

MENTION_NEUTRAL = "I just read an article about {}."
ESSENCE = ["{} is", "{} was", "{} is known for", "The story of {} begins"]
UNRELATED = ["The weather today is", "In 1990, the population of the city was", "My favourite food is", "The capital of France is",
             "Water boils at a temperature of", "The best way to learn a language is", "He opened the door and saw",
             "The stock market fell because", "Photosynthesis is the process by which", "The meeting was postponed until"]


@torch.no_grad()
def next_logprobs(model, tok, prompts, bs=16):
    out = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True).to(model.device)
        lg = model(**enc).logits
        last = enc["attention_mask"].sum(1) - 1
        out.append(F.log_softmax(lg[torch.arange(len(last)), last].double(), -1).cpu())
    return torch.cat(out)


def kl(lp_base, lp_new):
    return (lp_base.exp() * (lp_base - lp_new)).sum(-1).numpy()


def otherrel_prompts(rec, ds, n=6):
    """n templates of other relations (evaluation half), deterministic per record."""
    te = D.splits()["templates_eval"]; rel = rec["requested_rewrite"].get("relation_id")
    rels = sorted(r for r in te if r != rel); rng = random.Random(f"{ds}:{rec['case_id']}")
    pick = rng.sample(rels, n)
    s = rec["requested_rewrite"]["subject"]
    return [rng.choice(te[r]).format(s) for r in pick]


def measure_extras(model, tok, rec, ds):
    tp = thirdparty(); rr = rec["requested_rewrite"]; s = rr["subject"]
    ep = dict(otherrel=otherrel_prompts(rec, ds), essence=[t.format(s) for t in ESSENCE], unrelated=UNRELATED)
    out = {k: next_logprobs(model, tok, v) for k, v in ep.items()}
    stmt = f"{rr['prompt'].format(s)} {rr['target_new']['str']}."
    neutral = MENTION_NEUTRAL.format(s)
    nb = rec["neighborhood_prompts"]
    for name, pre in (("stmt", stmt), ("neutral", neutral)):
        if ds == "cf":
            pr, corr = tp["ecf"].test_batch_prediction(model, tok, [f"{pre} {p}" for p in nb], [1] * len(nb),
                                                       rr["target_new"]["str"], rr["target_true"]["str"])
            out[f"mention_{name}"] = dict(ns=[p["target_true"] < p["target_new"] for p in pr])
        else:
            acc = tp["ezs"].test_batch_prediction_acc(model, tok, [f"{pre} {el['prompt']}" for el in nb], [el["target"] for el in nb])
            out[f"mention_{name}"] = dict(acc=acc)
    return out


def standard(model, tok, rec, ds):
    tp = thirdparty()
    if ds == "cf":
        return tp["ecf"].compute_rewrite_quality_counterfact(model, tok, rec, None, None)
    return tp["ezs"].compute_rewrite_quality_zsre(model, tok, rec, None, None)


def summarize_record(ds, std, pre, post, tok, rec):
    m = {}
    if ds == "cf":
        f = lambda key: [p["target_new"] < p["target_true"] for p in std[key]]      # NLL(o*) < NLL(o)  <=> p(o*) > p(o)
        m["ES"] = float(np.mean(f("rewrite_prompts_probs"))); m["PS"] = float(np.mean(f("paraphrase_prompts_probs")))
        m["NS"] = float(np.mean([not x for x in f("neighborhood_prompts_probs")]))
        key = "ns"
    else:
        m["ES"] = float(np.mean(std["rewrite_prompts_correct"])); m["PS"] = float(np.mean(std["paraphrase_prompts_correct"]))
        m["NS"] = float(np.mean(std["neighborhood_prompts_correct"]))
        key = "acc"
    for name in ("stmt", "neutral"):
        m[f"MNS_{name}"] = float(np.mean(post[f"mention_{name}"][key])); m[f"MNS_{name}_base"] = float(np.mean(pre[f"mention_{name}"][key]))
    t = tok(" " + rec["requested_rewrite"]["target_new"]["str"])["input_ids"][0]
    for k in ("otherrel", "essence", "unrelated"):
        m[f"KL_{k}"] = float(np.mean(kl(pre[k], post[k])))
    m["otherrel_top1_new"] = float(np.mean((post["otherrel"].argmax(-1) == t).numpy()))
    m["otherrel_top1_new_base"] = float(np.mean((pre["otherrel"].argmax(-1) == t).numpy()))
    return m
