"""WILD evaluation (Yang et al., ACL 2025): judge and accuracy functions executed unchanged from the cloned
Revisit-Editing-Evaluation repository; question-only context, greedy decoding up to 50 tokens, stop at ".", "\\n", EOS."""
import ast, os
from . import config as C

FUNCS = ("normalize_answer", "exact_match_score", "llm_judge", "test_prediction_acc_real")
_NS = None


class QuestionOnly:  # hparams attribute read by test_prediction_acc_real
    context_type = "question-only"


def _load():
    global _NS
    if _NS is None:
        path = os.path.join(C.WILD, "easyeditor", "evaluate", "evaluate_utils.py")
        src = open(path).read(); tree = ast.parse(src)
        defs = {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in FUNCS}
        ns = {}
        exec("import string, time\nimport regex\nfrom openai import OpenAI\nfrom transformers import T5ForConditionalGeneration\n", ns)
        for f in FUNCS:
            exec(compile(defs[f], path, "exec"), ns)
        _NS = ns
    return _NS


def generate(model, tok, prompt, target):
    """-> (exact match, generated answer) for a rewrite / rephrase prompt."""
    return _load()["test_prediction_acc_real"](model, tok, QuestionOnly(), prompt, target, 0)


def locality_tokens(model, tok, prompt):
    return _load()["test_prediction_acc_real"](model, tok, QuestionOnly(), prompt, None, 0, locality=True)


def judge(question, target, prediction, api_key):
    return _load()["llm_judge"](question, target, prediction, api_key)
