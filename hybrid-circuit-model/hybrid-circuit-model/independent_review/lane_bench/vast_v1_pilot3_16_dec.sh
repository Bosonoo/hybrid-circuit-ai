#!/bin/bash
# v1.1's third pilot on the second rented machine (16 December 2026). Written by Claude (an AI assistant made by
# Anthropic). Pass marks: pass_marks_v1_pilot3.txt. Nothing here is a setting of a test: the arm, the size, the
# plan and the rates are those the pass marks give.
# usage, from anywhere:
#   bash vast_v1_pilot3_16_dec.sh go       the six runs side by side: arm CFB, the loop's and the reset line's
#                                          numbers at 0.002, picture worlds 1 and 2, seeds 1-3; then both digests
#   bash vast_v1_pilot3_16_dec.sh look     what each pilot network (pilots 2 and 3) draws for its world's held-back
#                                          pictures, on the processors (not a mark)
#   bash vast_v1_pilot3_16_dec.sh status   the clock, the card, each run's last line
set -u
cd "$(dirname "$0")"
PY=/venv/main/bin/python
W=/workspace
stamp() { date -u +"%Y-%m-%d %H:%M:%S UTC"; }
case "${1:-}" in
go)
  echo "$(stamp) pilot 3: arm CFB, a million numbers, 6000 updates of 64 x 256, new numbers at 0.002, picture worlds 1 and 2, six side by side"
  for w in 1 2; do
    $PY -I -B -u circuit_v1_long.py all --set pilot3_w$w --arm CFB --lr 0.125 --own 0.00032 --new 0.002 \
      --numbers 1000000 --plan 6000x64x256 --seeds 1,2,3 --world $w > $W/v1_pilot3_w$w.log 2>&1 &
  done
  wait
  echo "$(stamp) pilot 3 ended"
  grep -h "all ended" $W/v1_pilot3_w1.log $W/v1_pilot3_w2.log
  ;;
look)
  for s in pilot2_w1 pilot2_w2; do
    [ -f results/circuit_v1/$s/CF_s3.json ] && $PY -I -B -u circuit_v1_heldback_look.py run --set $s --arm CF --seeds 1,2,3
  done
  for s in pilot3_w1 pilot3_w2; do
    [ -f results/circuit_v1/$s/CFB_s3.json ] && $PY -I -B -u circuit_v1_heldback_look.py run --set $s --arm CFB --seeds 1,2,3
  done
  echo "$(stamp) the look ended"
  ;;
status)
  stamp
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  for s in pilot3_w1 pilot3_w2; do
    for f in results/circuit_v1/$s/logs/*.log; do echo "$s $(tail -n 1 "$f" | cut -c1-150)"; done
  done
  ;;
*)
  echo "usage: bash vast_v1_pilot3_16_dec.sh go | look | status"
  ;;
esac
