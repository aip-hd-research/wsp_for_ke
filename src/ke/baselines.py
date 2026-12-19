"""Baselines as thin wrappers around the unchanged upstream code (AlphaEdit: ROME, MEMIT, AlphaEdit; EVOKE: ROME-LTI; RETS).
Every editor has .touched (names of the parameters it changes) and .apply(record) (edits the model in place)."""
import os, sys, types
from pathlib import Path
import torch
from . import config as C
from .common import cwd, request_of, thirdparty

_ROOT = {"AlphaEdit": lambda: C.ALPHAEDIT, "EVOKE": lambda: C.EVOKE, "RETS": lambda: C.RETS}


def hparams_path(name):
    repo, rel = C.BASELINES[name]["hparams"].split(":")
    return os.path.join(_ROOT[repo](), rel)


def _set(hp, overrides):
    for k, v in overrides.items():
        setattr(hp, k, v)


class ROME:
    name = "ROME"

    def __init__(self, model, tok, **overrides):
        tp = thirdparty(); self.m, self.t = model, tok
        self.hp = tp["rome"].ROMEHyperParams.from_json(hparams_path("ROME")); _set(self.hp, overrides)
        self.hp.stats_dir = C.STATS_DIR
        self.touched = [self.hp.rewrite_module_tmp.format(l) + ".weight" for l in self.hp.layers]
        self._apply = tp["rome"].apply_rome_to_model

    def apply(self, rec):
        self._apply(self.m, self.t, [request_of(rec)], self.hp)


class ROMEPeriod(ROME):
    """ROME with the target " o*." (full stop appended): the WILD check of App. D.4."""
    name = "ROME-period"

    def apply(self, rec):
        req = request_of(rec); req["target_new"]["str"] = req["target_new"]["str"].rstrip() + "."
        self._apply(self.m, self.t, [req], self.hp)


class MEMIT:
    name = "MEMIT"

    def __init__(self, model, tok, **overrides):
        tp = thirdparty(); self.m, self.t = model, tok
        self.hp = tp["memit"].MEMITHyperParams.from_json(hparams_path("MEMIT")); _set(self.hp, overrides)
        self.hp.stats_dir = C.STATS_DIR
        self.touched = [self.hp.rewrite_module_tmp.format(l) + ".weight" for l in self.hp.layers]
        from memit.memit_main import apply_memit_to_model
        self._apply = apply_memit_to_model

    def apply(self, rec):
        self._apply(self.m, self.t, [request_of(rec)], self.hp)


class AlphaEdit:
    name = "AlphaEdit"

    def __init__(self, model, tok, **overrides):
        thirdparty(); self.m, self.t = model, tok
        from AlphaEdit.AlphaEdit_hparams import AlphaEditHyperParams
        from AlphaEdit.AlphaEdit_main import apply_AlphaEdit_to_model, get_cov
        self.hp = AlphaEditHyperParams.from_json(hparams_path("AlphaEdit")); _set(self.hp, overrides)
        self.hp.stats_dir = C.STATS_DIR
        self.touched = [self.hp.rewrite_module_tmp.format(l) + ".weight" for l in self.hp.layers]
        self._apply = apply_AlphaEdit_to_model
        D = model.config.n_inner or 4 * model.config.n_embd
        self.P = torch.zeros((len(self.hp.layers), D, D))
        for i, layer in enumerate(self.hp.layers):  # null-space projector, as upstream
            cov = get_cov(model, tok, self.hp.rewrite_module_tmp.format(layer), self.hp.mom2_dataset, self.hp.mom2_n_samples,
                          self.hp.mom2_dtype).cpu()
            U, S, _ = torch.linalg.svd(cov, full_matrices=False)
            small = (S < self.hp.nullspace_threshold).nonzero(as_tuple=True)[0]
            self.P[i] = U[:, small] @ U[:, small].T

    def apply(self, rec):
        cache_c = torch.zeros_like(self.P)  # single edit: no earlier keys
        self._apply(self.m, self.t, [request_of(rec)], self.hp, cache_c=cache_c, P=self.P)


def _import_with_own_util(path, modules, stub_sentence_transformers=False):
    """Import a repository with its own top-level `util` package, restoring AlphaEdit's `util` afterwards."""
    thirdparty()
    is_util = lambda k: k == "util" or k.startswith("util.")
    stash = {k: sys.modules.pop(k) for k in list(sys.modules) if is_util(k)}
    stub = stub_sentence_transformers and "sentence_transformers" not in sys.modules
    if stub:  # imported but unused by rome_lti/context.py
        st = types.ModuleType("sentence_transformers"); st.SentenceTransformer = None; st.util = None
        sys.modules["sentence_transformers"] = st
    sys.path.insert(0, path)
    try:
        with cwd(path):
            for m in modules:
                __import__(m)
    finally:
        sys.path.remove(path)
        for k in [k for k in sys.modules if is_util(k)]:
            del sys.modules[k]
        sys.modules.update(stash)
        if stub:
            del sys.modules["sentence_transformers"]
    return sys.modules[modules[0]]


_LTI = None


def _lti():
    global _LTI
    if _LTI is None:
        R = _import_with_own_util(os.path.join(os.path.abspath(C.EVOKE), "experiment"),
                                  ["rome_lti", "rome_lti.compute_u", "rome_lti.compute_v", "rome_lti.context"], True)
        R.compute_u.STATS_DIR = Path(C.STATS_DIR)
        _LTI = R
    return _LTI


def _fixed_get_edit_target(orig):
    """ROME-LTI fix: shift the target and lookup indices of the prefixed teacher prompts by the prefix length."""
    def get_edit_target(model, tok, request, hparams, context_prefix, rewriting_prompts, loc_prompts, target_idxs_start,
                        target_idxs_end, lookup_idxs):
        s = request["subject"]
        off = [len(tok((context_prefix + p).format(s))["input_ids"]) - len(tok(p.format(s))["input_ids"]) for p in rewriting_prompts]
        off += [0] * len(loc_prompts)
        return orig(model, tok, request, hparams, context_prefix, rewriting_prompts, loc_prompts,
                    [x + o for x, o in zip(target_idxs_start, off)], [x + o for x, o in zip(target_idxs_end, off)],
                    [x + o for x, o in zip(lookup_idxs, off)])
    return get_edit_target


class ROMELTI:
    name = "ROME-LTI"
    fix = False

    def __init__(self, model, tok, **overrides):
        R = _lti(); self.m, self.t = model, tok
        self.hp = R.ROMELTIHyperParams.from_json(hparams_path("ROME-LTI")); _set(self.hp, overrides)
        self.touched = [self.hp.rewrite_module_tmp.format(l) + ".weight" for l in self.hp.layers]
        self._R = R
        self._orig_get = R.context.get_edit_target

    def apply(self, rec):
        cv = self._R.compute_v
        cv.get_edit_target = _fixed_get_edit_target(self._orig_get) if self.fix else self._orig_get
        try:
            self._R.apply_rome_lti_to_model(self.m, self.t, [request_of(rec)], self.hp)
        finally:
            cv.get_edit_target = self._orig_get


class ROMELTIfix(ROMELTI):
    name = "ROME-LTI-fix"
    fix = True


_RETS = None


class RETS:
    name = "RETS"

    def __init__(self, model, tok, **overrides):
        global _RETS
        if _RETS is None:
            _RETS = _import_with_own_util(os.path.join(os.path.abspath(C.RETS), "code"),
                                          ["rets", "rets.compute_ur", "rets.compute_vr", "rets.rets_main"])
            _RETS.compute_ur.STATS_DIR = Path(C.STATS_DIR)
        R = _RETS; self.m, self.t = model, tok
        self.hp = R.RETSHyperParams.from_json(hparams_path("RETS"))
        cache = os.path.abspath(C.RETS_CACHE)
        self.hp.device = 0; self.hp.stats_dir = cache                 # the json says device 5
        _set(self.hp, overrides)
        self.touched = [self.hp.rewrite_module_tmp.format(l) + ".weight" for l in self.hp.layers]
        self._R = R
        # COUNTERFACT_RS is read as data/counterfact_rs.json relative to the cwd
        os.makedirs(os.path.join(cache, "data"), exist_ok=True)
        link = os.path.join(cache, "data", "counterfact_rs.json")
        if not os.path.exists(link):
            os.symlink(os.path.join(os.path.abspath(C.RETS), "dataset", "counterfact_rs.json"), link)
        with cwd(cache):
            for l in self.hp.layers:
                R.compute_ur.get_inv_cov_SC(model, tok, l, None, self.hp)

    def apply(self, rec):
        self._R.apply_rets_to_model(self.m, self.t, [request_of(rec)], self.hp)
