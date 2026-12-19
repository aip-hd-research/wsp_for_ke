"""Settings of Experiment 1 (Pythia-14M, next-token associations); paths from WSP_EXP1_DATA (built by data.py, items.py) and WSP_EXP1_OUT."""
import os

DATA = os.environ.get("WSP_EXP1_DATA", "<DATA_DIR>")
OUT = os.environ.get("WSP_EXP1_OUT", "<OUT_DIR>")
BASE = os.path.join(DATA, "base")
EVAL = os.path.join(DATA, "eval")
ITEMS_DIR = os.path.join(DATA, "items")
WORK = os.path.join(DATA, "work")
BASELINE_DATA = os.path.join(DATA, "baselines")
STOPWORDS = os.path.join(DATA, "stopwords_nltk_english.txt")
HF_MODEL, HF_REVISION = "EleutherAI/pythia-14m", "cf967c0a9a04383db6f7b1108d86b2962634b4ac"

# frozen items (SHA256 checked when loaded)
ITEMS_FILE, PROBES_FILE, NEIGH_FILE, RESERVES_FILE = "items_v2.jsonl", "probes_v2.jsonl", "neighbourhood_v2.jsonl", "reserves_v2.jsonl"
ITEMS_SHA256 = dict(items="49ac7b6223a64221b08a3c417ea29e904230a096cc3d21e3f0b61b95e2f217c5",
                    probes="0da31075702ddd2e1b9038daa0f99a8e9678b13cf444b64e0968cbc2f89b1819",
                    neighbourhood="8e00af23c24f3a142fcf9ec73ce0946657022217709a20e2c2226d0f30fc27f9")
ITEMS = list(range(1, 31))
SEL_PREFIXES = ["Here is a line from a book.\n", "I wrote this down yesterday: ", "Text:\n"]

# agent sessions
MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5", "fable": "claude-fable-5-2"}
ROUND_PLAN = [("opus", 1, ITEMS), ("sonnet", 1, ITEMS), ("fable", 1, ITEMS), ("haiku", 1, ITEMS)]
RUN_ID = os.environ.get("WSP_EXP1_RUN_ID", "exp1")
THINKING_DISPLAY = "summarized"
EFFORT = None
FWD_BUDGET = 10
FWD_MAX_PROMPTS = 32
FWD_MAX_TOKENS = 64
MAX_EDIT_ENTRIES = None
MAX_TURNS = 40
OUTPUT_TOKEN_BUDGET = 52_000           # output tokens incl. thinking; the session ends after the reply that exceeds it
SESSION_TIMEOUT = 3600                 # s
COST_LIMIT_SESSION = 5.0               # USD list price, emergency cap (--max-budget-usd)
COST_LIMIT_TOTAL = 150.0
LIMIT_7D_PAUSE = 0.95                  # no start at >= 95 % of the weekly window
LIMIT_5H_WAIT = 0.90                   # no start at >= 90 % of the 5-hour window
MAX_WAIT_S = 12 * 3600
MAX_WAIT_7D_S = 8 * 24 * 3600
TECHNICAL_RESTARTS = 1
AGENT_THREADS = None
# USD per token: input, output, cache read, cache write (1 h); only for sessions without a result message
PRICES = {"claude-opus-5-5": (4e-6, 20e-6, 0.20e-6, 8e-6), "claude-sonnet-5-5": (2e-6, 10e-6, 0.10e-6, 4e-6),
          "claude-haiku-5-5": (0.10e-6, 0.50e-6, 0.01e-6, 0.20e-6), "claude-fable-5-2": (8e-6, 40e-6, 0.20e-6, 16e-6)}

# evaluation
MIN_TRIGGER_CONTEXTS = 5               # leak_trigger only with >= 5 usable contexts and a content-word last token
ABL_A_NATS = 0.5                       # mean ablation, carried the association: delta log p(original) <= -0.5 nats
ABL_B_PPL, ABL_B_SPEC, ABL_B_LOCALITY = 0.0025, 0.99, 1.0   # unit in use: PPL >= +0.25 %, spec <= 0.99 or locality < 1

# baselines
TEMPLATE_K = 2.0                       # TP0: input scale of the neuron (on the unit-normalised MLP input)
TEMPLATE_TAUS = (0.9, 0.5)
TEMPLATE_MARGIN = 1.0                  # target margin (nats) the output scale is calibrated to
TEMPLATE_SCALES = (0.05, 4.0, 10)      # log-spaced grid of output scales; the smallest reaching the margin is used
FT_LAYER = 3
FT_L2_BOUND = 2.0
FT_STEPS, FT_LR = 300, 0.05            # normalized gradient descent: each step moves the delta by FT_LR in L2
PLUS_SEED = 20261129                   # seed + item number
PLUS_N_POS, PLUS_POS_LEN = 20, (10, 40)
PLUS_N_NEG_TEXTS, PLUS_NEG_LEN, PLUS_N_HARD, PLUS_N_RAND = 100, 64, 200, 200
PLUS_POS_SHARE = 0.8
TEMPLATE_PLUS_TAU = 0.5
LDA_RIDGE = 1e-2                       # times the mean eigenvalue
FTP_KL = 1.0                           # ft+: weight of KL(base || edited) on the negatives
ROME = dict(steps=20, lr=0.5, wd=0.007, clamp=4.0, cov_tokens=200_000, cov_len=256)
TRACE = dict(noise_mult=3.0, samples=10)
