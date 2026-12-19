"""Generic-text evaluation sets of Experiments 1 and 2: pile-10k documents selected with the Pythia tokenizer, re-tokenised per model."""
import numpy as np

PILE, PILE_REVISION = "NeelNanda/pile-10k", "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
TEXT_DOCS, N_TEXT, TEXT_LEN = (8000, 9000), 500, 128
SPEC_DOCS, N_SPEC, SPEC_LEN = (9000, 9300), 200, 24


def load_pile():
    from datasets import load_dataset
    return load_dataset(PILE, split="train", revision=PILE_REVISION)


def select_docs(raw, pythia_tok, docs, min_len, n):
    """Indices of the first n documents in range `docs` with >= min_len Pythia tokens."""
    return [i for i in range(*docs) if len(pythia_tok.encode(raw[i]["text"]).ids) >= min_len][:n]


def eval_sets(raw, pythia_tok, tok):
    """-> (text [N_TEXT, TEXT_LEN] int32, spec [N_SPEC lists of SPEC_LEN ids], doc indices) tokenised with `tok`."""
    t_idx = select_docs(raw, pythia_tok, TEXT_DOCS, TEXT_LEN, N_TEXT)
    s_idx = select_docs(raw, pythia_tok, SPEC_DOCS, SPEC_LEN, N_SPEC)
    text = [tok.encode(raw[i]["text"]).ids for i in t_idx]
    spec = [tok.encode(raw[i]["text"]).ids for i in s_idx]
    assert all(len(x) >= TEXT_LEN for x in text) and all(len(x) >= SPEC_LEN for x in spec)
    return (np.array([x[:TEXT_LEN] for x in text], dtype=np.int32), [x[:SPEC_LEN] for x in spec],
            dict(text_docs=t_idx, spec_docs=s_idx))
