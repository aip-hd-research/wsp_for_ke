#!/bin/bash
# Final evaluation of Experiment 3 (Tables 3 and 10, App. D.3). Set the KE_* variables of src/ke/config.py first; one GPU (~24 GB) per run, resumable.
# Keep the process split below: ROME's context prefixes and the AND reader's generic-text statistics are computed at each process's first edited fact.
set -e
cd "$(dirname "$0")"
R=${RESULTS:-results}; mkdir -p $R/final $R/final_ripple $R/final_analysis $R/final_disjoint $R/dev
REP=18760,19060,17536,11460,15811          # zsRE replacement facts (pool) for the 5 test facts without a WILD target
L13='{"layers": [13]}'

# label (file prefix)  method        hyperparameters
RUNS=(
  "Writer        Writer        {}"
  "WriterD       WriterD       {}"
  "WriterAND     WriterAND     {}"
  "ROMEL13       ROME          $L13"
  "ROMELTIfixL13 ROME-LTI-fix  $L13"
  "ROMELTIL13    ROME-LTI      $L13"
  "ROME          ROME          {}"
  "ROMELTI       ROME-LTI      {}"
  "AlphaEdit     AlphaEdit     {}"
  "MEMIT         MEMIT         {}"
  "RETS          RETS          {}"
)

for row in "${RUNS[@]}"; do
  read -r P M HP <<< "$row"
  python run_eval.py --method $M --hp "$HP" --ds zsre --split test --n 200 --out $R/final/${P}_zsre.jsonl
  python run_eval.py --method $M --hp "$HP" --ds zsre --split test --out $R/final/${P}_zsre.jsonl
  python run_eval.py --method $M --hp "$HP" --ds zsre --split pool --ids $REP --out $R/final/${P}_zsre.jsonl
  python run_eval.py --method $M --hp "$HP" --ds cf --split test --wild-only --n 393 --out $R/final/${P}_cf.jsonl   # first 200 WILD facts
  python run_eval.py --method $M --hp "$HP" --ds cf --split test --out $R/final/${P}_cf.jsonl
  python run_ripple.py --method $M --hp "$HP" --n 300 --out $R/final_ripple/${P}_popular.jsonl
  python run_ripple.py --method $M --hp "$HP" --out $R/final_ripple/${P}_popular.jsonl
done

# Writer at layer 17 (App. D.3), in three parts as for the reported numbers
L17='{"layer": 17}'
for ds in zsre cf; do
  python run_eval.py --method Writer --hp "$L17" --ds $ds --split test --start 0 --n 334 --out $R/final/WriterL17_${ds}_p1.jsonl
  python run_eval.py --method Writer --hp "$L17" --ds $ds --split test --start 334 --n 333 --out $R/final/WriterL17_${ds}_p2.jsonl
  python run_eval.py --method Writer --hp "$L17" --ds $ds --split test --start 667 --n 333 --out $R/final/WriterL17_${ds}_p3.jsonl
done
python run_eval.py --method Writer --hp "$L17" --ds zsre --split pool --ids $REP --out $R/final/WriterL17_zsre_p4.jsonl
cat $R/final/WriterL17_zsre_p{1,2,3,4}.jsonl > $R/final/WriterL17_zsre.jsonl
cat $R/final/WriterL17_cf_p{1,2,3}.jsonl > $R/final/WriterL17_cf.jsonl
python run_ripple.py --method Writer --hp "$L17" --out $R/final_ripple/WriterL17_popular.jsonl

# App. D.4 caveat (dev split): ROME with and without a full stop appended to the target
python run_eval.py --method ROME --ds zsre --split dev --start 50 --n 80 --out $R/dev/ROME_zsre.jsonl
python run_eval.py --method ROME-period --ds zsre --split dev --start 50 --n 80 --out $R/dev/ROMEperiod_zsre.jsonl

# WILD judge (needs OPENAI_API_KEY; --offline uses only judge_cache.jsonl)
python judge_wild.py --wild-only $R/final/{Writer,WriterD,WriterAND,WriterL17,ROMEL13,ROMELTIfixL13,ROMELTIL13,ROME,ROMELTI,AlphaEdit,MEMIT,RETS}_{zsre,cf}.jsonl
python judge_wild.py --cache $R/final/judge_cache.jsonl $R/dev/ROME_zsre.jsonl $R/dev/ROMEperiod_zsre.jsonl

# statistics (CPU)
python analyze.py --results $R --out $R/final_analysis
python reader_analysis.py --results $R --out $R/final_analysis/reader_analysis.json
for ds in cf zsre; do
  python disjointness.py negatives --ds $ds --out $R/final_disjoint/neg_$ds.json
  python disjointness.py wild --ds $ds --out $R/final_disjoint/wild_$ds.json
done
python disjointness.py negatives --ds zsre --split pool --ids $REP --out $R/final_disjoint/neg_zsre_rep5.json
python disjointness.py wild --ds zsre --split pool --ids $REP --out $R/final_disjoint/wild_zsre_rep5.json
