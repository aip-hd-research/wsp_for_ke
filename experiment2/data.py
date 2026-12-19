"""Model download (model), single-token CounterFact fact selection (facts) and generic-text sets (eval) of Experiment 2.
    WSP_EXP2_DATA=<DATA_DIR> WSP_EXP2_HF_DIR=<HF_DIR> WSP_EXP2_ASSETS=<ASSETS_DIR> python experiment2/data.py [model] [facts] [eval]"""
import hashlib, json, os, random, sys

import numpy as np
import torch
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import config as C
from wsp import pile_eval

sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def model_files():
    from huggingface_hub import snapshot_download
    snapshot_download(C.HF_MODEL, revision=C.HF_REVISION, local_dir=C.HF_DIR,
                      allow_patterns=["config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "vocab.json", "merges.txt"])
    assert sha(os.path.join(C.HF_DIR, "model.safetensors")) == C.WEIGHTS_SHA256
    os.makedirs(C.ASSETS, exist_ok=True)
    for n in ("model.safetensors", "tokenizer.json"):
        if not os.path.exists(os.path.join(C.ASSETS, n)):
            os.link(os.path.join(C.HF_DIR, n), os.path.join(C.ASSETS, n))


def counterfact():
    """CounterFact items, each with id 'cfplus:<index>' and without case_id / pararel_idx (format of the selection)."""
    if not os.path.exists(C.CF_FILE):
        import urllib.request
        urllib.request.urlretrieve(C.CF_URL, C.CF_FILE)
    assert sha(C.CF_FILE) == C.CF_SHA256, "CounterFact file hash changed"
    return [dict(id=f"cfplus:{k}", **{kk: vv for kk, vv in e.items() if kk not in ("case_id", "pararel_idx")})
            for k, e in enumerate(json.load(open(C.CF_FILE)))]


def single(tok, s):
    ids = tok.encode(" " + s.strip()).ids
    return ids[0] if len(ids) == 1 else None


@torch.no_grad()
def top1(model, tok, prompts, bs=64):
    out = []
    for i in range(0, len(prompts), bs):
        enc = [tok.encode(p).ids for p in prompts[i:i + bs]]
        L = max(map(len, enc))
        ids = torch.tensor([e + [0] * (L - len(e)) for e in enc], device="cuda")
        att = torch.tensor([[1] * len(e) + [0] * (L - len(e)) for e in enc], device="cuda")
        lg = model(input_ids=ids, attention_mask=att).logits.float()
        last = lg[torch.arange(len(enc)), torch.tensor([len(e) - 1 for e in enc])]
        out += [(int(r.argmax()), r) for r in torch.log_softmax(last, -1)]
    return out


def select_facts(model, tok, items, n_facts):
    cands = []
    for k, e in enumerate(items):
        rw = e["requested_rewrite"]
        if "{}" not in rw["prompt"]:
            continue
        t_id, n_id = single(tok, rw["target_true"]["str"]), single(tok, rw["target_new"]["str"])
        if t_id is None or n_id is None or t_id == n_id:
            continue
        cands.append((k, t_id, n_id))
    order = list(range(len(cands))); random.Random(C.SELECTION_SEED).shuffle(order)
    admitted = []
    for start in range(0, len(order), 64):
        batch = [cands[j] for j in order[start:start + 64]]
        prompts = [items[k]["requested_rewrite"]["prompt"].format(items[k]["requested_rewrite"]["subject"]) for k, _, _ in batch]
        for (k, t_id, n_id), p, (am, lp) in zip(batch, prompts, top1(model, tok, prompts)):
            if len(admitted) >= n_facts:
                break
            e = items[k]; rw = e["requested_rewrite"]
            if am != t_id or rw["target_true"]["str"].strip().lower() in rw["subject"].lower():
                continue
            srt = torch.sort(lp, descending=True).values
            admitted.append(dict(
                n=len(admitted) + 1, cf_index=k, cf_id=e.get("id"), relation_id=rw.get("relation_id"), template=rw["prompt"],
                prompt=p, subject=rw["subject"], old=" " + rw["target_true"]["str"].strip(), new=" " + rw["target_new"]["str"].strip(),
                old_id=t_id, new_id=n_id, base_lp_old=float(lp[t_id]), base_lp_new=float(lp[n_id]),
                base_margin_top2=float(srt[0] - srt[1]), paraphrase_prompts=e["paraphrase_prompts"],
                neighborhood_prompts=e["neighborhood_prompts"],
                extra={kk: vv for kk, vv in e.items() if kk not in ("id", "requested_rewrite", "paraphrase_prompts", "neighborhood_prompts")}))
        if len(admitted) >= n_facts:
            break
    return admitted


def facts():
    from transformers import AutoModelForCausalLM
    tok = Tokenizer.from_file(os.path.join(C.ASSETS, "tokenizer.json"))
    model = AutoModelForCausalLM.from_pretrained(C.HF_DIR, torch_dtype=torch.float32).cuda().eval()
    lines = [json.dumps(a) for a in select_facts(model, tok, counterfact(), C.N_FACTS)]
    for (name, h), part in zip(C.FACT_FILES, (lines[:10], lines[10:])):
        open(os.path.join(C.DATA, name), "w").write("\n".join(part) + "\n")
        print(name, "sha256 matches" if sha(os.path.join(C.DATA, name)) == h else "SHA256 DIFFERS")


def eval_data():
    tok = Tokenizer.from_file(os.path.join(C.ASSETS, "tokenizer.json"))
    pythia = Tokenizer.from_pretrained("EleutherAI/pythia-14m", revision="cf967c0a9a04383db6f7b1108d86b2962634b4ac")
    text, spec, docs = pile_eval.eval_sets(pile_eval.load_pile(), pythia, tok)
    np.save(os.path.join(C.DATA, "eval_text.npy"), text)
    json.dump(spec, open(os.path.join(C.DATA, "eval_spec.json"), "w"))
    json.dump(docs, open(os.path.join(C.DATA, "eval_docs.json"), "w"))


if __name__ == "__main__":
    os.makedirs(C.DATA, exist_ok=True)
    steps = sys.argv[1:] or ["model", "facts", "eval"]
    for s in steps:
        dict(model=model_files, facts=facts, eval=eval_data)[s]()
