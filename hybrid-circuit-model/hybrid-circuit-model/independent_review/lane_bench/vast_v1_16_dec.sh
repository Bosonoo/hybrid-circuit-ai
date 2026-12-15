#!/bin/bash
# v1 on the wider picture world, on the second rented machine (16 December 2026). Written by Claude (an AI assistant
# made by Anthropic). Pass marks: pass_marks_v1_pilot2.txt, and pass_marks_v1_run3.txt for the full-size run if the
# pilot's rule calls for it. Nothing here is a setting of a test: the sizes, plans and rates are those the pass
# marks give.
# usage, from anywhere:
#   bash vast_v1_16_dec.sh check             the selftests of the wider world's text and of the long practice
#   bash vast_v1_16_dec.sh pilot2 [UPDATES]  pilot 2: arm CF at a million numbers on picture world 1 and on picture
#                                            world 2, three seeds each, six side by side, then both digests
#   bash vast_v1_16_dec.sh go3 LR PLAN       run 3: three seeds of arm CF at five million numbers on picture world 2
#   bash vast_v1_16_dec.sh status SET        the clock, the card, each run's last line
set -u
cd "$(dirname "$0")"
PY=/venv/main/bin/python
W=/workspace
OWN=${V1_OWN:-0.00032}           # the starting rate of the bank's own numbers (CL6's, and run 2's)
stamp() { date -u +"%Y-%m-%d %H:%M:%S UTC"; }
case "${1:-}" in
check)
  $PY -I -B -u desk_world2.py check | tail -n 1
  $PY -I -B -u circuit_v1_long.py check | tail -n 3
  ;;
pilot2)
  UPD=${2:-6000}
  TAIL=""
  [ "$UPD" != "6000" ] && TAIL="_u$UPD"   # the one revision allowed runs under its own set names
  echo "$(stamp) pilot 2: arm CF, a million numbers, $UPD updates of 64 x 256, picture worlds 1 and 2, six side by side"
  for w in 1 2; do
    $PY -I -B -u circuit_v1_long.py all --set pilot2_w$w$TAIL --arm CF --lr 0.125 --own $OWN --numbers 1000000 \
      --plan ${UPD}x64x256 --seeds 1,2,3 --world $w > $W/v1_pilot2_w$w$TAIL.log 2>&1 &
  done
  wait
  echo "$(stamp) pilot 2 ended"
  grep -h "all ended" $W/v1_pilot2_w1$TAIL.log $W/v1_pilot2_w2$TAIL.log
  ;;
go3)
  echo "$(stamp) run 3: set run3, arm CF, picture world 2, rate $2, bank rate $OWN, plan $3"
  $PY -I -B -u circuit_v1_long.py all --set run3 --arm CF --lr "$2" --own $OWN --numbers 5000000 --plan "$3" \
    --seeds 1,2,3 --world 2
  echo "$(stamp) run 3 ended"
  ;;
status)
  stamp
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  for f in results/circuit_v1/$2/logs/*.log; do echo "$(basename "$f"): $(tail -n 1 "$f" | cut -c1-170)"; done
  ;;
*)
  echo "usage: bash vast_v1_16_dec.sh check | pilot2 [UPDATES] | go3 LR PLAN | status SET"
  ;;
esac
