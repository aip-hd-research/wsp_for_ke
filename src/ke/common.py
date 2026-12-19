"""Model loading, weight snapshots and the import of the AlphaEdit repository."""
import contextlib, os, sys
from pathlib import Path
import torch
from . import config as C

DEV = "cuda"
_tp = None


@contextlib.contextmanager
def cwd(path):
    old = os.getcwd(); os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def thirdparty():
    """Import the AlphaEdit repository once (util.globals reads globals.yml from the cwd)."""
    global _tp
    if _tp is None:
        tp = os.path.abspath(C.ALPHAEDIT)
        if tp not in sys.path:
            sys.path.insert(0, tp)
        with cwd(tp):
            import util.globals  # noqa: F401  (reads globals.yml from the cwd before anything else imports it)
            import rome, memit, AlphaEdit  # noqa: F401
            import memit.memit_main, AlphaEdit.AlphaEdit_main
            from experiments.py import eval_utils_counterfact as ecf, eval_utils_zsre as ezs
        # MEMIT / AlphaEdit read the covariance dir from globals.yml, ROME from hparams.stats_dir
        memit.memit_main.STATS_DIR = Path(C.STATS_DIR); AlphaEdit.AlphaEdit_main.STATS_DIR = Path(C.STATS_DIR)
        _tp = dict(rome=rome, memit=memit, AlphaEdit=AlphaEdit, ecf=ecf, ezs=ezs)
    return _tp


def load_model(device=DEV):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(C.MODEL, torch_dtype=torch.float32).to(device).eval()
    model.config._name_or_path = "gpt2-xl"      # the third-party code keys the covariance cache on this name
    for p in model.parameters():
        p.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(C.MODEL); tok.pad_token = tok.eos_token
    return model, tok


class WeightGuard:
    """Snapshot of named parameters; restore() puts the original values back."""
    def __init__(self, model, names):
        self.p = dict(model.named_parameters())
        self.saved = {n: self.p[n].detach().clone() for n in names}

    def delta(self):
        return {n: (self.p[n].detach() - w) for n, w in self.saved.items()}

    @torch.no_grad()
    def restore(self):
        for n, w in self.saved.items():
            self.p[n].copy_(w)


def request_of(rec):
    rr = rec["requested_rewrite"]
    return {"case_id": rec["case_id"], "prompt": rr["prompt"], "subject": rr["subject"], "target_new": dict(rr["target_new"]),
            "target_true": dict(rr["target_true"])}
