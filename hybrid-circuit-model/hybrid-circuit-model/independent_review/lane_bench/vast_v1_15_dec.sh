#!/bin/bash
# v1's full-size runs on the second rented machine (15 December 2026). Written by Claude (an AI assistant made by
# Anthropic). Pass marks: pass_marks_v1_run1.txt and its notes. Nothing here is a setting of a test: the set, the arm,
# the size, the plan and the rates are given on the line or in the environment, as the pass marks' notes give them.
# Run 1 is the default (set run1, arm CH). Another run names itself, for example the run with links that remember:
#   V1_SET=run2 V1_ARM=CFH V1_OWN=0.00032 bash vast_v1_15_dec.sh go 0.125 PLAN
#   V1_SET=run2 V1_ARM=CFH V1_LR=0.125 bash vast_v1_15_dec.sh rates 0.00032,0.0008,0.002 PLAN   (the bank's own rates)
# usage, from anywhere:
#   bash vast_v1_15_dec.sh check                    the selftests of the text, the tests and the long practice
#   bash vast_v1_15_dec.sh time                     100 updates in each stage's shape, three side by side
#   bash vast_v1_15_dec.sh rates LRS PLAN           the rate search (seed 7, 600 updates, the rates side by side)
#   bash vast_v1_15_dec.sh go LR PLAN               the three marked runs side by side, then the digest
#   bash vast_v1_15_dec.sh peek [card]              runs still practising, tested as they stand (their saved places)
#   bash vast_v1_15_dec.sh status                   the clock, the card, each run's last line
#   bash vast_v1_15_dec.sh enc FILE NAME            a copy of a text file at /workspace/NAME.txt for reading through
#                                                   a browser (runs of spaces as ~N~, empty lines as ~e~, sha256 last)
set -u
cd "$(dirname "$0")"
PY=/venv/main/bin/python
W=/workspace
SET=${V1_SET:-run1}
ARM=${V1_ARM:-CH}
NUM=${V1_NUM:-5000000}
OWN=${V1_OWN:-}                  # arms CF and CFH: the starting rate of the bank's own numbers
LR=${V1_LR:-0.125}               # the circuit's starting rate, for the timing runs and for a search of the bank's own rate
OWNARG=""
[ -n "$OWN" ] && OWNARG="--own $OWN"
BANKED=""
case "$ARM" in CF|CFH) BANKED=1;; esac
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
      $PY -I -B -u circuit_v1_long.py run --set $SET --arm $ARM --seed $s --lr $LR $OWNARG --numbers $NUM \
        --plan 12000x$shape --tag time$shape --stop 100 > $W/v1_time_${SET}_${shape}_s$s.log 2>&1 &
    done
    wait
    tail -q -n 1 $W/v1_time_${SET}_${shape}_s?.log
  done
  echo "$(stamp) timing ended"
  ;;
rates)
  echo "$(stamp) rate search: rates $2, plan $3"
  if [ -n "$BANKED" ]; then
    $PY -I -B -u circuit_v1_long.py rates --set $SET --arm $ARM --numbers $NUM --plan "$3" --lrs "$2" --lr $LR
  else
    $PY -I -B -u circuit_v1_long.py rates --set $SET --arm $ARM --numbers $NUM --plan "$3" --lrs "$2"
  fi
  echo "$(stamp) rate search ended"
  ;;
go)
  echo "$(stamp) the marked runs of set $SET, arm $ARM: rate $2${OWN:+, bank rate $OWN}, plan $3"
  $PY -I -B -u circuit_v1_long.py all --set $SET --arm $ARM --lr "$2" $OWNARG --numbers $NUM --plan "$3" --seeds 1,2,3
  echo "$(stamp) the marked runs ended"
  ;;
peek)
  # runs still practising, tested as they stand, from their saved places; on the processors unless "card" is said
  echo "$(stamp) a look at the saved places of set $SET, arm $ARM"
  if [ "${2:-}" = "card" ]; then
    $PY -I -B -u circuit_v1_long.py peek --set $SET --arm $ARM --seeds 1,2,3
  else
    $PY -I -B -u circuit_v1_long.py peek --set $SET --arm $ARM --seeds 1,2,3 --cpu
  fi
  echo "$(stamp) the look ended"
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
  echo "usage: bash vast_v1_15_dec.sh check | time | rates LRS PLAN | go LR PLAN | peek [card] | status | enc FILE NAME"
  ;;
esac
