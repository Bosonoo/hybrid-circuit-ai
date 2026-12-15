#!/bin/bash
# v1.1's fifth pilot on the second rented machine (16 December 2026). Written by Claude (an AI assistant made by
# Anthropic). Pass marks: pass_marks_v1_pilot5.txt. Nothing here is a setting of a test: the arms, the size, the
# plan and the rates are those the pass marks give.
# usage, from anywhere (ARM is cf, the default, or cfb: the arm pilot 3's rule picks):
#   bash vast_v1_pilot5_16_dec.sh go4 [ARM]     picture world 4 (legs said before they are drawn, and paths),
#                                               seeds 1-3, three side by side; then the digest
#   bash vast_v1_pilot5_16_dec.sh go5 [ARM]     picture world 5 (the legs without the paths), the same
#   bash vast_v1_pilot5_16_dec.sh look          what each of these networks draws for the held-back pictures
#   bash vast_v1_pilot5_16_dec.sh status        the clock, the card, each run's last line
set -u
cd "$(dirname "$0")"
PY=/venv/main/bin/python
W=/workspace
stamp() { date -u +"%Y-%m-%d %H:%M:%S UTC"; }
go() {                                    # $1 the picture world, $2 the arm
  local w=$1 arm=${2:-cf}
  if [ "$arm" = "cfb" ]; then
    echo "$(stamp) pilot 5: arm CFB, new numbers at 0.002, a million numbers, 6000 updates of 64 x 256, picture world $w, three side by side"
    $PY -I -B -u circuit_v1_long.py all --set pilot5_w${w}_cfb --arm CFB --lr 0.125 --own 0.00032 --new 0.002 \
      --numbers 1000000 --plan 6000x64x256 --seeds 1,2,3 --world $w > $W/v1_pilot5_w${w}_cfb.log 2>&1
    grep -h "all ended" $W/v1_pilot5_w${w}_cfb.log
  else
    echo "$(stamp) pilot 5: arm CF, a million numbers, 6000 updates of 64 x 256, picture world $w, three side by side"
    $PY -I -B -u circuit_v1_long.py all --set pilot5_w$w --arm CF --lr 0.125 --own 0.00032 --numbers 1000000 \
      --plan 6000x64x256 --seeds 1,2,3 --world $w > $W/v1_pilot5_w$w.log 2>&1
    grep -h "all ended" $W/v1_pilot5_w$w.log
  fi
  echo "$(stamp) pilot 5, picture world $w, arm $arm: ended"
}
case "${1:-}" in
go4) go 4 "${2:-cf}" ;;
go5) go 5 "${2:-cf}" ;;
look)
  for s in pilot5_w4 pilot5_w5; do
    [ -f results/circuit_v1/$s/CF_s3.json ] && $PY -I -B -u circuit_v1_heldback_look.py run --set $s --arm CF --seeds 1,2,3
    [ -f results/circuit_v1/${s}_cfb/CFB_s3.json ] && $PY -I -B -u circuit_v1_heldback_look.py run --set ${s}_cfb --arm CFB --seeds 1,2,3
  done
  echo "$(stamp) the look ended"
  ;;
status)
  stamp
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  for s in pilot5_w4 pilot5_w4_cfb pilot5_w5 pilot5_w5_cfb; do
    for f in results/circuit_v1/$s/logs/*.log; do [ -f "$f" ] && echo "$s $(tail -n 1 "$f" | cut -c1-150)"; done
  done
  ;;
*)
  echo "usage: bash vast_v1_pilot5_16_dec.sh go4 [cf|cfb] | go5 [cf|cfb] | look | status"
  ;;
esac
