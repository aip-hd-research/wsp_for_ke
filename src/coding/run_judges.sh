#!/bin/bash
# Double coding of one blinded coding set by judges A (claude-opus-5-5) and B (claude-sonnet-5-5) via headless Claude Code; needs a Claude subscription.
# Usage: CODING_DIR=<CODING_DIR> SET=exp2gpu PROMPT=experiment2/coding/judge_prompt_with_code.txt CODEBOOK=experiment2/coding/codebook.txt bash src/coding/run_judges.sh
# Reads <SET>_blind/ and <SET>_batches.json in CODING_DIR, writes <SET>_out_{A,B}/; existing outputs are skipped.
set -u
C=${CODING_DIR:?}; S=${SET:?}; CLI=${CLAUDE_CLI:-claude}; PAR=${PAR:-4}
cp "${PROMPT:?}" "$C/${S}_judge_prompt.txt"; cp "${CODEBOOK:?}" "$C/codebook.txt"
mkdir -p "$C/${S}_out_A" "$C/${S}_out_B" "$C/${S}_raw"; LOG=$C/${S}_coding.log
job() { b=$1; j=$2; m=$3; out=$C/${S}_out_$j/batch_$b.jsonl; [ -s "$out" ] && return
  files=$(python3 -c "import json;print(', '.join(s+'.txt' for s in json.load(open('$C/${S}_batches.json'))[$b-1]))")
  p="Read $C/${S}_judge_prompt.txt and follow it exactly as your instructions. Substitute: {codebook} = $C/codebook.txt ; {blind_dir} = $C/${S}_blind ; {files} = $files ; {out} = $out. Read each session file completely (in chunks if large). Do not open any other files except the codebook named in the instructions. Do not overwrite an existing output file."
  echo "[$(date -u +%FT%T)] start batch $b judge $j" >> "$LOG"
  "$CLI" -p --model "$m" --output-format json --allowedTools "Read" "Write" "Bash(python3:*)" --add-dir "$C" -- "$p" > "$C/${S}_raw/batch_${b}_$j.json" 2>&1
  echo "[$(date -u +%FT%T)] done batch $b judge $j lines=$(wc -l < "$out" 2>/dev/null || echo 0)" >> "$LOG"; }
NB=$(python3 -c "import json;print(len(json.load(open('$C/${S}_batches.json'))))")
for b in $(seq 1 "$NB"); do for j in A B; do
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 20; done
  [ $j = A ] && m=claude-opus-5-5 || m=claude-sonnet-5-5
  job "$b" "$j" "$m" &
  sleep 5
done; done
wait; echo "[$(date -u +%FT%T)] all $NB batches done" >> "$LOG"
