"""Settings of Experiment 3: paths (KE_* environment variables), seeds, splits, hyperparameters, statistics.
Code names in result files: Writer = CMEQ, Writer with disjoint contexts = CMEQD, Writer + AND reader = FTAN0."""
import os

# paths
MODEL = os.environ.get("KE_MODEL", "openai-community/gpt2-xl")
STATS_DIR = os.environ.get("KE_STATS_DIR", "data/stats")                # <dir>/gpt2-xl/wikipedia_stats/
DATA_DIR = os.environ.get("KE_DATA_DIR", "data")                        # counterfact.json, zsre_mend_eval.json
SPLITS = os.environ.get("KE_SPLITS", os.path.join(DATA_DIR, "splits.json"))
ALPHAEDIT = os.environ.get("KE_ALPHAEDIT", "third_party/AlphaEdit")
EVOKE = os.environ.get("KE_EVOKE", "third_party/EVOKE")                 # ROME-LTI
RETS = os.environ.get("KE_RETS", "third_party/RETS")
RETS_CACHE = os.environ.get("KE_RETS_CACHE", "third_party/rets_cache")
WILD = os.environ.get("KE_WILD", "third_party/Revisit-Editing-Evaluation")
RIPPLE = os.environ.get("KE_RIPPLE", "third_party/RippleEdits")

# seeds / splits
SPLIT_SEED = 20261207
N_DEV, N_TEST = 300, 1000
EVAL_SEED = 20261207             # torch seed + case_id
RIPPLE_SEED = 20261212           # torch seed + case_id
ZSRE_REPLACEMENT_FACTS = [18760, 19060, 17536, 11460, 15811]   # replace the 5 test facts without a WILD target

# Writer: v* = argmin NLL(o*|P) + lam * KL(N_rel u N_ment u N_stmt) + kappa * KL(E) + wd * ||delta|| / ||v0||^2   (App. D.2)
WRITER = dict(
    layer=13,
    lam=1.0,
    kappa=0.0625,      # E = "{s} is a", as in ROME
    steps=25, lr=0.5, wd=0.5, clamp=4.0, stop=0.05,
    n_neg=6,           # N_ment = n_neg, N_stmt = max(2, n_neg // 2), N_rel = n_neg (+ n_neg // 2 query-format on zsRE)
    n_rel_templates=4, # added to P, each under 3 prefixes
    seed=0,
)

# AND reader
AND_READER = dict(
    layer=47,          # MLP receiving the added neuron
    n_rel_templates=4, n_prefix=5, n_neg=8,
    feats=("otherrel", "nonlast", "mention", "post"),     # conditions (ii)-(v); (i) always used
    negs=("noflag", "otherrel", "othersubj", "mention", "stmt", "essence", "post"),
    n_generic=64,      # pool CF records for the generic-text statistics
    generic_seed=12345,
    rho=0.1,           # ridge x mean diagonal of the generic covariance
    margin=2.0, l2=1e-3, fit_steps=300, fit_lr=0.05,
    lam_kl=1.0, kl_ess=0.1, steps=30, lr=0.5, clamp=4.0, wd=0.1, stop=0.05, chunk=16,
    seed=0,
)

# baselines: upstream hyperparameter files, unchanged (overrides in experiment3/run_all.sh)
BASELINES = {
    "ROME": dict(hparams="AlphaEdit:hparams/ROME/gpt2-xl.json"),                    # layer 17
    "MEMIT": dict(hparams="AlphaEdit:hparams/MEMIT/gpt2-xl.json"),                  # layers 13-17
    "AlphaEdit": dict(hparams="AlphaEdit:hparams/AlphaEdit/gpt2-xl.json"),          # layers 13-17
    "ROME-LTI": dict(hparams="EVOKE:experiment/hparams/ROME-LTI/gpt2-xl.json"),     # layer 17, as released
    "RETS": dict(hparams="RETS:code/hparams/RETS/gpt2-xl.json"),                    # layer 35
}

# statistics
BOOTSTRAP = dict(B=10000, seed=1)
MDE_FACTOR = 2.80                # x bootstrap SD of the paired difference (80 % power, alpha 0.05)
