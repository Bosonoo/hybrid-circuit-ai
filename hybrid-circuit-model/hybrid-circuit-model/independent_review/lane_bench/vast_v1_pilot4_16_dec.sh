#!/bin/bash
# v1.1's fourth pilot on the second rented machine (16 December 2026). Written by Claude (an AI assistant made by
# Anthropic). Pass marks: pass_marks_v1_pilot4.txt. Nothing here is a setting of a test: the arms, the size, the
# plan and the rates are those the pass marks give.
# usage, from anywhere:
#   bash vast_v1_pilot4_16_dec.sh go [UPDATES]    arm CF on picture world 3 (the picture said before it is drawn
#                                                 from memory), seeds 1-3, three side by side; then the digest
#   bash vast_v1_pilot4_16_dec.sh cfb [UPDATES]   the same with arm CFB at CL7's revision's rates (set pilot4_w3_cfb);
#                                                 run only if pilot 3's rule picks CFB
#   bash vast_v1_pilot4_16_dec.sh look            what each of these networks draws for the held-back pictures
#   bash vast_v1_pilot4_16_dec.sh status          the clock, the card, each run's last line
set -u
cd "$(dirname "$0")"
PY=/venv/main/bin/python
W=/workspace
UPD=${2:-6000}
TAIL=""
[ "$UPD" != "6000" ] && TAIL="_u$UPD"     # another length would run under its own set names (the pass marks allow none)
stamp() { date -u +"%Y-%m-%d %H:%M:%S UTC"; }
case "${1:-}" in
go)
  echo "$(stamp) pilot 4: arm CF, a million numbers, $UPD updates of 64 x 256, picture world 3, three side by side"
  $PY -I -B -u circuit_v1_long.py all --set pilot4_w3$TAIL --arm CF --lr 0.125 --own 0.00032 --numbers 1000000 \
    --plan ${UPD}x64x256 --seeds 1,2,3 --world 3 > $W/v1_pilot4_w3$TAIL.log 2>&1
  echo "$(stamp) pilot 4 (CF) ended"
  grep -h "all ended" $W/v1_pilot4_w3$TAIL.log
  ;;
cfb)
  echo "$(stamp) pilot 4: arm CFB, new numbers at 0.002, a million numbers, $UPD updates, picture world 3, three side by side"
  $PY -I -B -u circuit_v1_long.py all --set pilot4_w3_cfb$TAIL --arm CFB --lr 0.125 --own 0.00032 --new 0.002 \
    --numbers 1000000 --plan ${UPD}x64x256 --seeds 1,2,3 --world 3 > $W/v1_pilot4_w3_cfb$TAIL.log 2>&1
  echo "$(stamp) pilot 4 (CFB) ended"
  grep -h "all ended" $W/v1_pilot4_w3_cfb$TAIL.log
  ;;
look)
  [ -f results/circuit_v1/pilot4_w3$TAIL/CF_s3.json ] && $PY -I -B -u circuit_v1_heldback_look.py run --set pilot4_w3$TAIL --arm CF --seeds 1,2,3
  [ -f results/circuit_v1/pilot4_w3_cfb$TAIL/CFB_s3.json ] && $PY -I -B -u circuit_v1_heldback_look.py run --set pilot4_w3_cfb$TAIL --arm CFB --seeds 1,2,3
  echo "$(stamp) the look ended"
  ;;
status)
  stamp
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  for s in pilot4_w3$TAIL pilot4_w3_cfb$TAIL; do
    for f in results/circuit_v1/$s/logs/*.log; do [ -f "$f" ] && echo "$s $(tail -n 1 "$f" | cut -c1-150)"; done
  done
  ;;
*)
  echo "usage: bash vast_v1_pilot4_16_dec.sh go [UPDATES] | cfb [UPDATES] | look | status"
  ;;
esac
