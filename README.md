# wsp_for_ke

Code for the paper **<TITLE>** (<arXiv link>). We let Claude models read small policy networks (Experiment 0), edit next-token associations in Pythia-14M (Experiment 1) and insert counterfactual facts into GPT-2 XL (Experiment 2) without gradients, code their transcripts with two LLM judges, and consolidate the agents' multi-layer constructions into an editing method, the **Writer** and the **AND reader**, evaluated on zsRE, CounterFact and RippleEdits (Experiment 3).

## Reproducibility

- The agent and reader sessions of Experiments 0–2 and the transcript coding run through the Claude Code CLI. They need a Claude subscription, and they are not deterministic. The runners are included, but rerunning them gives new sessions, not the reported ones.
- Reproducible from stored outputs: the scoring of the submitted edits, the construction classes, the agreement statistics, and the tables of Experiments 0–2 (except the row "Link layer 17 to ROME" of Table 8).
- Experiment 3 is fully reproducible. The WILD judge (GPT-4o mini) needs an OpenAI key, or an existing judge cache.
- Not included: the session transcripts and the method variants discarded while developing the Writer (App. D.2).

## Installation

Python 3.10, one GPU with 24 GB for GPT-2 XL.

```
python3.10 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=$PWD/src
```

The agent sandbox of Experiments 1–2 uses its own interpreter, built with `src/wsp/sandbox/make_sandbox_python.sh <PYTHON3.10_PREFIX> <DST> [gpu]`. Afterwards set `WSP_SANDBOX_PY` (CPU) or `WSP_SANDBOX_PY_GPU`.

### Third-party code

Not included. Clone each repository at the given commit and set the variable to its path (see `experiment3/paths.example.sh`). No patches are needed. Our adaptations, including the teacher-position fix of ROME-LTI and the loading of the WILD functions, live in `src/ke/baselines.py` and `src/ke/wild.py`.

| Repository | Commit | Variable | License | Used for |
|---|---|---|---|---|
| https://github.com/jianghoucheng/AlphaEdit | `b84624f44dfe8fc6cd9e41df916c44124a0c46dc` | `KE_ALPHAEDIT` | MIT | ROME, MEMIT, AlphaEdit (Exp 2 Block 2b, Exp 3) |
| https://github.com/Acruxos/EVOKE | `c5f8b8ac02a13325895828694d697b07bc6342be` | `KE_EVOKE` | MIT | ROME-LTI |
| https://github.com/sunshower-liu/RETS | `337e24da4ecc4cb82222394df6e4d4e30ed0cb89` | `KE_RETS` | no license; only imported, never redistributed | RETS |
| https://github.com/WanliYoung/Revisit-Editing-Evaluation | `61ccca3c1ecdb3976c9c0924e9352f3e64cc7d48` | `KE_WILD` | Apache-2.0 | WILD generation and judge, CounterFact WILD data |
| https://github.com/edenbiran/RippleEdits | `54f3b88af4895a3aacb580ec63ce7ae857185040` | `KE_RIPPLE` | MIT | RippleEdits benchmark and templates |

### Models and data

| Item | Source | License |
|---|---|---|
| GPT-2 XL | `openai-community/gpt2-xl`, rev `15ea56dee5df4983c59b2538573817e1667135e2` | MIT |
| Pythia-14M | `EleutherAI/pythia-14m`, rev `cf967c0a9a04383db6f7b1108d86b2962634b4ac` | Apache-2.0 |
| Pile samples | `NeelNanda/pile-10k` rev `127bfedcd5047750df5ccf3a12979a47bfa0bafa`; `EleutherAI/pile_val_test` | see dataset cards |
| CounterFact, zsRE | https://memit.baulab.info/data/dsets/ | see ROME/MEMIT and MEND releases |
| ROME second-moment statistics (GPT-2 XL, Wikipedia) | https://memit.baulab.info/data/stats/; set `KE_STATS_DIR` | MIT |
| NLTK English stopwords | `nltk_data` | Apache-2.0 |

Experiment 0 generates all of its data itself.

## Repository layout

```
src/wsp/      agent harness, sandbox, forward-pass oracle, shared evaluation helpers (Exp 1-2)
src/coding/   transcript condensing, blinding, judges, agreement, process tables (Exp 1-2)
src/ke/       Writer, AND reader, baselines, WILD, evaluation, all Exp 3 hyperparameters (config.py)
experiment0/  preliminary study: games, PPO, variants, control, reading runs, analysis (settings: wsr/config.py)
experiment1/  Pythia-14M: items, sessions, scoring, baselines (TP0, ROME, ft), tables (config.py)
experiment2/  GPT-2 XL: fixed/open, with code and without code (nocode/), Block 2b, tables (config.py)
experiment3/  runs and statistics of the Writer study (run_all.sh)
```

The agent prompts, architecture descriptions, judge prompts and the codebook are included verbatim as `.txt` files under `experiment*/prompts/` and `experiment*/coding/`. The codebook and the judge prompts are in German, as they were used.

## Running the experiments

**Experiment 0.** Run from `experiment0/`, all on CPU except the reading runs:

```
baselines.py → calibrate_variants.py → train.py → select_pairs.py → make_controls.py → run_reading.py → judge_queue.py → analyse.py
```

Each script takes `--work <DIR>`.

**Experiment 1.** Set `WSP_EXP1_DATA` and `WSP_EXP1_OUT`, then run:

```
data.py → items.py → run_sessions.py → score.py → baselines.py → tables.py
```

`baselines.py` runs in four stages, in this order: `--stage tp0`, `data`, `layer`, `plus`.

**Experiment 2.**
1. Set `WSP_EXP2_DATA`, `WSP_EXP2_HF_DIR` and `WSP_EXP2_ASSETS`.
2. Run `data.py`, then `WSP_EXP2_CONDITION=fixed|open run_sessions.py`, then `score.py`.
3. The condition without code runs `nocode/run_sessions.py`, then `nocode/score.py`.
4. Block 2b runs `block2b.py deltas` and then `block2b.py score`.
5. Finally run `tables.py`.

**Transcript coding.** Run with `python -m coding.<module>`:

```
condense → blind → run_judges.sh → compare → consolidate → agreement → exp1_process / exp2_process
```

**Experiment 3.** Copy `experiment3/paths.example.sh` to `paths.sh` and fill it in. Then run `bash experiment3/run_all.sh`, followed by `analyze.py`, `reader_analysis.py` and `disjointness.py`. The script `judge_wild.py --offline` reuses a judge cache.

ROME's context prefixes and the AND reader's generic-text statistics are computed once per process, at the first edited fact. `run_all.sh` therefore keeps the process split of the reported runs.

## Paper tables and figures

| Paper | Script |
|---|---|
| Figure 1 | `experiment0/scripts/analyse.py` → `report/fig1.png` |
| Table 1 | `experiment1/tables.py` |
| Figure 2, Appendix B numbers | `experiment1/tables.py`, `experiment1/baselines.py` |
| Table 2 (incl. ROME/MEMIT/AlphaEdit in the caption) | `experiment2/tables.py` (Block 2b: `experiment2/block2b.py`) |
| Table 3 | `experiment3/analyze.py` |
| Table 4 | `experiment0/wsr/variants.py`, `experiment0/wsr/config.py` |
| Table 5, control and variant numbers | `experiment0/scripts/analyse.py` |
| Table 6 | `python -m coding.exp1_process` |
| Table 7 | `experiment2/tables.py` |
| Table 8 | `python -m coding.exp2_process` |
| Table 9 | `experiment2/tables.py` |
| Table 10, Holm tests, MDE | `experiment3/analyze.py` |
| Table 11 | `src/ke/writer.py`, `src/ke/config.py` |
| AND-reader analysis (App. D) | `experiment3/reader_analysis.py` |
| Judge agreement (App. E) | `python -m coding.agreement` |

## License

MIT, see `LICENSE`. Third-party repositories, models and data keep their own licenses (see above).
