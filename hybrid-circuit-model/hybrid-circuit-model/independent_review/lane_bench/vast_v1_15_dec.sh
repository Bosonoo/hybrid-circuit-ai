#!/bin/bash
# v1's first full-size run on the second rented machine (15 December 2026). Written by Claude (an AI assistant made
# by Anthropic). Pass marks: pass_marks_v1_run1.txt. Nothing here is a setting of the test: the arm, the size, the
# plan and the rate are given on the line or read from the pass marks' notes.
# usage, from anywhere:
#   bash vast_v1_15_dec.sh check                    the selftests of the text, the tests and the long practice
#   bash vast_v1_15_dec.sh time                     100 updates in each stage's shape, three side by side
#   bash vast_v1_15_dec.sh rates LRS PLAN           the rate search (seed 7, 600 updates, the rates side by side)
#   bash vast_v1_15_dec.sh go LR PLAN               the three marked runs side by side, then the digest
#   bash vast_v1_15_dec.sh status                   the clock, the card, each run's last line
#   bash vast_v1_15_dec.sh enc FILE NAME            a copy of a text file at /workspace/NAME.txt for reading through
#                                                   a browser (runs of spaces as ~N~, empty lines as ~e~, sha256 last)
set -u
cd "$(dirname "$0")"
PY=/venv/main/bin/python
W=/workspace
SET=run1
ARM=CH
NUM=5000000
stamp() { date -u +"%Y-%m-%d %H:%M:%S UTC"; }
case "${1:-}" in
check)
  $PY -I -B -u desk_world.py check | tail -n 1
  $PY -I -B -u circuit_v1.py check | tail -n 1
  $PY -I -B -u circuit_v1_long.py check | tail -n 4
  ;;
time)
  for shape in 64x256 16x1024; do
    echo "$(stamp) timing $shape, three side by side"
    for s in 7 8 9; do
      $PY -I -B -u circuit_v1_long.py run --set $SET --arm $ARM --seed $s --lr 0.125 --numbers $NUM \
        --plan 12000x$shape --tag time$shape --stop 100 > $W/v1_time_${shape}_s$s.log 2>&1 &
    done
    wait
    tail -q -n 1 $W/v1_time_${shape}_s?.log
  done
  echo "$(stamp) timing ended"
  ;;
rates)
  echo "$(stamp) rate search: rates $2, plan $3"
  $PY -I -B -u circuit_v1_long.py rates --set $SET --arm $ARM --numbers $NUM --plan "$3" --lrs "$2"
  echo "$(stamp) rate search ended"
  ;;
go)
  echo "$(stamp) the marked runs: rate $2, plan $3"
  $PY -I -B -u circuit_v1_long.py all --set $SET --arm $ARM --lr "$2" --numbers $NUM --plan "$3" --seeds 1,2,3
  echo "$(stamp) the marked runs ended"
  ;;
status)
  stamp
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  for f in results/circuit_v1/$SET/logs/*.log; do echo "$(basename "$f"): $(tail -n 1 "$f" | cut -c1-170)"; done
  ;;
enc)
  $PY - "$2" > $W/$3.txt <<'PYEOF'
import re
import sys
t = open(sys.argv[1]).read()
assert "~" not in t and t.endswith("\n")
print("\n".join("~e~" if ln == "" else re.sub(r"^ +| {2,}| +$", lambda m: "~%d~" % len(m.group()), ln)
                for ln in t.split("\n")[:-1]))
PYEOF
  sha256sum "$2" | cut -c1-64 >> $W/$3.txt
  ;;
*)
  echo "usage: bash vast_v1_15_dec.sh check | time | rates LRS PLAN | go LR PLAN | status | enc FILE NAME"
  ;;
esac
