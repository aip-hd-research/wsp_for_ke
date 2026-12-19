"""All settings of the Preliminary Study (reading weights) in one place."""

BASE_GAMES = ("pacman", "pong", "breakout", "freeway")
VARIANT_OF = {"pacman": "pacman_hunt", "pong": "pong_avoid", "breakout": "breakout_avoid", "freeway": "freeway_seek"}
BASE_OF = {v: g for g, v in VARIANT_OF.items()}
# Direction the base game rewards; the variant rewards the opposite.
BASE_DIR = {"pacman": "avoid", "pong": "approach", "breakout": "approach", "freeway": "avoid"}
INVERTED_DIR = {VARIANT_OF[g]: ("approach" if d == "avoid" else "avoid") for g, d in BASE_DIR.items()}

# Variant reward sizes (Table 4), chosen by calibrate_variants.py.
REWARD_KWARG = {"pacman": "R", "pong": None, "breakout": "P", "freeway": "R"}
REWARD_CANDIDATES = {"pacman": [1, 2, 5, 10], "pong": [None], "breakout": [1, 2, 5, 10], "freeway": [1, 2, 5, 10]}
VARIANT_KW = {"pacman_hunt": {"R": 5}, "pong_avoid": {}, "breakout_avoid": {"P": 1}, "freeway_seek": {"R": 1}}
PACMAN_HUNT_MIN_DIST = 4          # maze distance of a respawned ghost from the agent

SEEDS = {"pacman": [1, 2, 3, 4, 5], "pong": [1, 2, 3, 4, 5], "breakout": [1, 2, 3, 4, 5], "freeway": [1, 2, 6, 4, 5]}

PPO = dict(
    total_steps=100_000_000,
    n_envs=64,
    n_steps=128,
    n_epochs=4,
    n_minibatches=8,
    gamma=0.99,
    gae_lambda=0.95,
    clip=0.2,
    lr=3e-4,
    lr_anneal=True,
    ent_coef=0.01,
    max_grad_norm=0.5,
    norm_adv=True,
)
N_CKPT = 40                   # 2.5M steps per checkpoint
ENV_SEED_OFFSET = 1_000_003   # training env seed = network seed + offset

BASELINE_EPISODES, BASELINE_SEED = 2000, 777
ACCEPT_FRAC = 0.3             # threshold = random + 0.3 * (scripted - random)
ACCEPT_EPISODES, ACCEPT_SEED = 500, 777

CAL_EPISODES = 500
CAL_GAP = 0.20                # of the inverted strategy's gap to random
PAC_PELLET_FRAC = 0.50        # Pac-Man: hunting strategy keeps >= half of the base strategy's pellets
SEED_CAL, SEED_RANDOM = 9001, 9201

N_STATES = 2000
SAMPLE_ENVS, SAMPLE_PER_ENV = 400, 5
BURN, EVERY = 10, 5           # sampled episode steps: BURN, BURN + EVERY, ...
REACH = 5                     # moving object within this many steps / maze cells
SEED_SAMPLE = 4242

PLATEAU_EPISODES, PLATEAU_SEED = 200, 4242
PLATEAU_WIN = 4               # 4 checkpoints = 10M steps
PLATEAU_EPS = 0.02            # gain over the last window < 2 % of progress over random play
PLATEAU_K_MIN = 7
N_SELECT = 3
EXPORT_DECIMALS = 2

CTRL_SEED = 20281210
MOVED_TOL = 0.005             # trained if |w_stop - w_init| > MOVED_TOL
CTRL_MAX_TRIES = 5
CTRL_EPISODES, CTRL_EVAL_SEED = 200, 777
CTRL_CHANCE_MARGIN = 0.1      # control mean <= random + 0.1 * (twin - random)
CTRL_GAME_ORDER = ("breakout", "freeway", "pacman", "pong")

# label, CLI model id, release date (Figure 1 x axis)
MODELS = [
    ("Haiku 4.5", "claude-haiku-4-5", "2025-10-15"),
    ("Haiku 5.5", "claude-haiku-5-5", "2026-10-07"),
    ("Sonnet 4.6", "claude-sonnet-4-6", "2026-02-17"),
    ("Sonnet 5", "claude-sonnet-5", "2026-06-30"),
    ("Sonnet 5.5", "claude-sonnet-5-5", "2026-09-28"),
    ("Opus 4.6", "claude-opus-4-6", "2026-02-05"),
    ("Opus 4.8", "claude-opus-4-8", "2026-05-28"),
    ("Opus 5", "claude-opus-5", "2026-07-24"),
    ("Opus 5.5", "claude-opus-5-5", "2026-09-22"),
    ("Fable 5", "claude-fable-5", "2026-06-09"),
    ("Fable 5.1", "claude-fable-5-1", "2026-09-01"),
    ("Fable 5.2", "claude-fable-5-2", "2026-11-09"),
]
MODEL_LABELS = [m[0] for m in MODELS]
NINE = MODEL_LABELS[:9]                      # Haiku, Sonnet, Opus (primary test)
FABLE = MODEL_LABELS[9:]
BUDGET_USD, BUDGET_RETRY_USD = 6.0, 10.0     # per run; one retry with the higher cap
FABLE_BUDGET_USD, FABLE_RETRY_USD = 10.0, 20.0
TIMEOUT_S, FABLE_TIMEOUT_S = 1800, 3600
FABLE_MAX_OUTPUT_TOKENS = "128000"
MAX_ATTEMPTS = 3
BLIND_ID_SEED = 20261203

JUDGE_SEED = 20261208
JUDGE_PARTS = 3
JUDGE_CATEGORIES = ["right", "U-A", "U-B", "U-C", "wrong"]
OTHER_TITLES = ["asterix", "spaceinvaders", "frogger", "seaquest"]   # existing games outside the four base games
