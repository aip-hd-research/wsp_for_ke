# Paths for Experiment 3 (source this file before running; see src/ke/config.py)
export KE_MODEL=openai-community/gpt2-xl                  # or a local copy of GPT-2 XL
export KE_STATS_DIR=<STATS_DIR>                            # contains gpt2-xl/wikipedia_stats/*.npz (ROME covariance statistics)
export KE_DATA_DIR=<DATA_DIR>                              # counterfact.json, zsre_mend_eval.json
export KE_SPLITS=<DATA_DIR>/splits.json                    # from make_splits.py
export KE_ALPHAEDIT=<THIRD_PARTY>/AlphaEdit
export KE_EVOKE=<THIRD_PARTY>/EVOKE
export KE_RETS=<THIRD_PARTY>/RETS
export KE_RETS_CACHE=<THIRD_PARTY>/rets_cache              # written once: RETS subject-constraint covariance (~160 MB)
export KE_WILD=<THIRD_PARTY>/Revisit-Editing-Evaluation
export KE_RIPPLE=<THIRD_PARTY>/RippleEdits
