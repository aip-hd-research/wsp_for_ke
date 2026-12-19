"""Base model, generic-text sets and stopword list of Experiment 1.
    WSP_EXP1_DATA=<DATA_DIR> python experiment1/data.py"""
import json, os, shutil, sys

import numpy as np
import torch
from safetensors.numpy import save_file, load_file
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import config as C
from neox_numpy import NeoX
from wsp import pile_eval

CHECK_TEXTS = ["The capital of France is", "Monday, Tuesday, Wednesday,",
               "Once upon a time there was a little girl who lived in a village near the forest. She", "New",
               "import numpy as np\nimport", ", ".join(str(i) for i in range(1, 32))]


def export_base():
    os.makedirs(C.BASE, exist_ok=True)
    m = AutoModelForCausalLM.from_pretrained(C.HF_MODEL, revision=C.HF_REVISION, dtype=torch.float32).eval()
    tok = AutoTokenizer.from_pretrained(C.HF_MODEL, revision=C.HF_REVISION)
    sd = {k: v.detach().numpy().copy() for k, v in m.state_dict().items() if not k.endswith(("attention.bias", "masked_bias", "rotary_emb.inv_freq"))}
    save_file(sd, os.path.join(C.BASE, "model.safetensors"))
    tok.save_pretrained(os.path.join(C.BASE, "tok"))
    shutil.copyfile(os.path.join(C.BASE, "tok", "tokenizer.json"), os.path.join(C.BASE, "tokenizer.json"))
    shutil.rmtree(os.path.join(C.BASE, "tok"))
    ref = AutoModelForCausalLM.from_pretrained(C.HF_MODEL, revision=C.HF_REVISION, dtype=torch.float64, attn_implementation="sdpa").eval()
    net = NeoX({k: v.astype(np.float64) for k, v in load_file(os.path.join(C.BASE, "model.safetensors")).items()})
    mx = 0.0
    for t in CHECK_TEXTS:
        ids = tok(t)["input_ids"]
        with torch.no_grad():
            mx = max(mx, float(np.abs(ref(torch.tensor([ids])).logits[0].numpy() - net.logits(ids)).max()))
    print("numpy forward vs HF float64: max |d logit| =", mx)
    assert mx <= 1e-3


def eval_sets():
    os.makedirs(C.EVAL, exist_ok=True)
    tok = Tokenizer.from_file(os.path.join(C.BASE, "tokenizer.json"))
    text, spec, _ = pile_eval.eval_sets(pile_eval.load_pile(), tok, tok)
    np.save(os.path.join(C.EVAL, "text_eval.npy"), text)
    json.dump(spec, open(os.path.join(C.EVAL, "spec_prompts.json"), "w"))


def stopwords():
    from nltk.corpus import stopwords as sw
    open(C.STOPWORDS, "w").write("\n".join(sw.words("english")) + "\n")


if __name__ == "__main__":
    export_base(); eval_sets(); stopwords()
