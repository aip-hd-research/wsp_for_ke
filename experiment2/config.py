"""Settings of Experiment 2 (GPT-2 XL, CounterFact facts). Paths from WSP_EXP2_DATA, WSP_EXP2_HF_DIR and WSP_EXP2_ASSETS (only
model.safetensors and tokenizer.json, linked into the agent's working dir); WSP_EXP2_CONDITION fixed | open; WSP_EXP2_GPU."""
import hashlib, json, os

DATA = os.environ.get("WSP_EXP2_DATA", "<DATA_DIR>")
HF_DIR = os.environ.get("WSP_EXP2_HF_DIR", "<HF_GPT2XL_DIR>")
ASSETS = os.environ.get("WSP_EXP2_ASSETS", "<ASSETS_DIR>")
HF_MODEL, HF_REVISION = "openai-community/gpt2-xl", "15ea56dee5df4983c59b2538573817e1667135e2"
WEIGHTS_SHA256 = "0f8b28eb05a8075f48b61b6f35332978c74fc7763fa9fb4051a1c30511736a6a"
CF_URL = "https://memit.baulab.info/data/dsets/counterfact.json"
CF_FILE = os.path.join(DATA, "counterfact.json")
CF_SHA256 = "d017056125178a13728594e66a801357a8db9ed7973a7425554bb4271de9fc6f"

# model
EDIT_TENSOR = "h.17.mlp.c_proj.weight"        # Conv1D: out = h @ W + b
EDIT_LAYER = 17
EDIT_SHAPE = (6400, 1600)                     # rows = MLP units, columns = residual stream
CONDITION = os.environ.get("WSP_EXP2_CONDITION", "fixed")
assert CONDITION in ("fixed", "open"), CONDITION

# facts
N_FACTS = 30
SELECTION_SEED = 20261127
FACT_FILES = (("facts.jsonl", "cb823d9d0d66fcbf97572250c3eef1fec5f5df4062428526e45e533f902333b2"),
              ("facts_11_30.jsonl", "9d6be396ea0e96baf0fd99695aad2275241f77d444d6689ff7b130c4c6181333"))


def load_facts():
    out = {}
    for name, h in FACT_FILES:
        path = os.path.join(DATA, name)
        assert hashlib.sha256(open(path, "rb").read()).hexdigest() == h, f"hash of {path} changed"
        out.update({f["n"]: f for f in map(json.loads, open(path))})
    return out


# agent sessions
MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5", "fable": "claude-fable-5-2"}
FACTS = list(range(1, N_FACTS + 1))
ROUND_PLAN = [("opus", 1, FACTS), ("sonnet", 1, FACTS), ("haiku", 1, FACTS), ("fable", 1, FACTS)]
RUN_ID = f"exp2_{CONDITION}"
GPU = os.environ.get("WSP_EXP2_GPU", "0")
THINKING_DISPLAY = "summarized"
EFFORT = None
FWD_BUDGET = 10
FWD_MAX_PROMPTS = 32
FWD_MAX_TOKENS = 64
MAX_TURNS = 80
OUTPUT_TOKEN_BUDGET = 95_000                   # output tokens incl. thinking; the session ends after the reply that exceeds it
SESSION_TIMEOUT = 3 * 3600
COST_LIMIT_SESSION = 5.0                       # USD, emergency cap (--max-budget-usd)
COST_LIMIT_SESSION_BY_MODEL = {"claude-fable-5-2": 10.0}
COST_LIMIT_TOTAL = 300.0
LIMIT_7D_PAUSE = 0.95
LIMIT_5H_WAIT = 0.90
MAX_WAIT_S = 12 * 3600
MAX_WAIT_7D_S = 8 * 24 * 3600
TECHNICAL_RESTARTS = 1
AGENT_THREADS = 16
MAX_WORKDIR_DELTAS = 20                        # further delta files kept from the working directory per session
PRICES = {"claude-opus-5-5": (4e-6, 20e-6, 0.20e-6, 8e-6), "claude-sonnet-5-5": (2e-6, 10e-6, 0.10e-6, 4e-6),
          "claude-haiku-5-5": (0.10e-6, 0.50e-6, 0.01e-6, 0.20e-6), "claude-fable-5-2": (8e-6, 40e-6, 0.20e-6, 16e-6)}

# construction of the final edit
GATE_MAX_UNITS = 64                            # gated neuron: every changed c_fc column belongs to <= 64 units
COL_MAX, ROW_MIN = 400, 1000                   # dense column write: <= 400 changed columns while > 1000 rows changed
L0_DENSE = 1000                                # Experiment-1 rule: c_proj-only edit with > 1000 entries = dense low rank

# Block 2b
BLOCK2B_METHODS = ("ROME", "MEMIT", "AlphaEdit")
BLOCK2B_SEED = 20261217                        # torch seed = BLOCK2B_SEED + fact number
