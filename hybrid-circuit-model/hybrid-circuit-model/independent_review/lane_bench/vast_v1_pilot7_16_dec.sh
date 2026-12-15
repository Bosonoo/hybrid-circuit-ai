#!/bin/bash
# The seventh pilot on a rented machine (16 December 2026): pilot 6's six new kinds of turn split in two.
# desk_world7.py asks the picture's three alone (steps shown and named, what it last drew, a picture of its own
# choosing), desk_world8.py the talk's three alone (everything told, who is in a room, a count compared).
# Written by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_v1_pilot7.txt.
# Nothing here is a setting of a test: the arm, the size, the plan and the rates are those the pass marks give.
# usage, from anywhere:
#   bash vast_v1_pilot7_16_dec.sh check          the selftests of the texts, the practice script and the chat
#   bash vast_v1_pilot7_16_dec.sh go             picture world 7, then picture world 8: arm CFB, seeds 1-3 side by
#                                                side for each; each set's digest when it ends
#   bash vast_v1_pilot7_16_dec.sh status         the clock, the card, each run's last line
#   bash vast_v1_pilot7_16_dec.sh enc FILE NAME  a copy of a text file at /workspace/NAME.txt for reading through a
#                                                browser (runs of spaces as ~N~, empty lines as ~e~, sha256 last)
set -u
cd "$(dirname "$0")"
PY=/venv/main/bin/python
W=/workspace
stamp() { date -u +"%Y-%m-%d %H:%M:%S UTC"; }
case "${1:-}" in
check)
  for n in 2 3 4 5 6 7 8; do
    f=desk_world$n.py
    echo "$f: $($PY -I -B -u $f check | tail -n 1)"
  done
  $PY -I -B -u circuit_v1_long.py check | tail -n 9
  $PY -I -B -u circuit_v1_chat.py check | tail -n 6
  echo "$(stamp) the selftests ended"
  ;;
go)
  for w in 7 8; do
    echo "$(stamp) pilot 7: arm CFB, new numbers at 0.002, a million numbers, 6000 updates of 64 x 256," \
      "picture world $w"
    $PY -I -B -u circuit_v1_long.py all --set pilot7_w${w}_cfb --arm CFB --lr 0.125 --own 0.00032 --new 0.002 \
      --numbers 1000000 --plan 6000x64x256 --seeds 1,2,3 --world $w > $W/v1_pilot7_w${w}_cfb.log 2>&1
    grep -h "all ended" $W/v1_pilot7_w${w}_cfb.log
  done
  echo "$(stamp) pilot 7: ended"
  ;;
status)
  stamp
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  for w in 7 8; do
    for f in results/circuit_v1/pilot7_w${w}_cfb/logs/*.log; do
      [ -f "$f" ] && echo "pilot7_w${w}_cfb $(tail -n 1 "$f" | cut -c1-150)"
    done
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
  echo "usage: bash vast_v1_pilot7_16_dec.sh check | go | status | enc FILE NAME"
  ;;
esac
