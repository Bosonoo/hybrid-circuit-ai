#!/bin/bash
# v1.1's full-size run (set run3) on the second rented machine (16 December 2026). Written by Claude (an AI
# assistant made by Anthropic). Pass marks: pass_marks_v1_run3.txt. Nothing here is a setting of a test: the arm, the
# size, the plan, the rates and the picture world are those the pass marks give.
# usage, from anywhere (WORLD is the picture world the pilots' rules gave: 3, 4 or 5):
#   bash vast_v1_run3_16_dec.sh time WORLD   a timing run in the run's own shape: 100 updates, three side by side
#                                            (set run3_time, seeds 7-9; not marked)
#   bash vast_v1_run3_16_dec.sh go WORLD     the marked runs: seeds 1-3 side by side, then the digest
#   bash vast_v1_run3_16_dec.sh peek         the runs tested as they stand, from their saved places, on the processors
#   bash vast_v1_run3_16_dec.sh look         what each finished network draws for the held-back pictures
#   bash vast_v1_run3_16_dec.sh status       the clock, the card, each run's last line
#   bash vast_v1_run3_16_dec.sh enc FILE NAME   a copy of a text file at /workspace/NAME.txt for reading through a
#                                            browser (runs of spaces as ~N~, empty lines as ~e~, sha256 last)
set -u
cd "$(dirname "$0")"
PY=/venv/main/bin/python
W=/workspace
ARM=CFB                                  # the arm pilot 3's rule picked
LR=0.125; OWN=0.00032; NEW=0.002         # the circuit's rate, the bank's own, the loop's and the reset line's
NUM=5000000                              # v1's size
PLAN=28000x64x256,28000x64x256           # run 2's plan
stamp() { date -u +"%Y-%m-%d %H:%M:%S UTC"; }
world() { case "$1" in 3|4|5) ;; *) echo "say the picture world: 3, 4 or 5"; exit 2 ;; esac; }
case "${1:-}" in
time)
  world "${2:-}"
  echo "$(stamp) timing: arm $ARM, $NUM numbers, 64 x 256, picture world $2, three side by side"
  mkdir -p results/circuit_v1/run3_time                     # the set's world, written once, before the three start
  [ -f results/circuit_v1/run3_time/world.txt ] || echo "$2" > results/circuit_v1/run3_time/world.txt
  for s in 7 8 9; do
    $PY -I -B -u circuit_v1_long.py run --set run3_time --arm $ARM --seed $s --lr $LR --own $OWN --new $NEW \
      --numbers $NUM --plan 12000x64x256 --tag time64x256 --stop 100 --world "$2" > $W/v1_time_run3_s$s.log 2>&1 &
  done
  wait
  tail -q -n 1 $W/v1_time_run3_s?.log
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
  echo "$(stamp) timing ended"
  ;;
go)
  world "${2:-}"
  echo "$(stamp) run 3: set run3, arm $ARM, picture world $2, rates $LR / $OWN / $NEW, plan $PLAN"
  $PY -I -B -u circuit_v1_long.py all --set run3 --arm $ARM --lr $LR --own $OWN --new $NEW --numbers $NUM \
    --plan $PLAN --seeds 1,2,3 --world "$2"
  echo "$(stamp) run 3 ended"
  ;;
peek)
  echo "$(stamp) a look at the saved places of set run3"
  $PY -I -B -u circuit_v1_long.py peek --set run3 --arm $ARM --seeds 1,2,3 --cpu
  echo "$(stamp) the look ended"
  ;;
look)
  $PY -I -B -u circuit_v1_heldback_look.py run --set run3 --arm $ARM --seeds 1,2,3
  echo "$(stamp) the look ended"
  ;;
status)
  stamp
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  for f in results/circuit_v1/run3/logs/*.log; do
    [ -f "$f" ] && echo "$(basename "$f"): $(tail -n 1 "$f" | cut -c1-170)"
  done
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
  echo "usage: bash vast_v1_run3_16_dec.sh time WORLD | go WORLD | peek | look | status | enc FILE NAME"
  ;;
esac
