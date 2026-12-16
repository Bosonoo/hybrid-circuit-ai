#!/bin/bash
# The ninth pilot on a rented machine (16 December 2026): pilot 8's turns (a real thing and a drawing of it, the
# owner's idea of 15 December) at half the share. desk_world10.py is desk_world9.py with one turn in twenty of its
# two kinds where that text has one in ten, and nothing else changed.
# Written by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_v1_pilot9.txt.
# Nothing here is a setting of a test: the arm, the size, the plan and the rates are those the pass marks give.
# usage, from anywhere:
#   bash vast_v1_pilot9_16_dec.sh check          the selftests of the texts, the practice script, the chat, the look
#   bash vast_v1_pilot9_16_dec.sh go             picture world 10: arm CFB, seeds 1-3 side by side; then the digest
#   bash vast_v1_pilot9_16_dec.sh look           the look at the three finished networks (not a mark)
#   bash vast_v1_pilot9_16_dec.sh checkgo        check; go and look only if every selftest passed; else nothing starts
#   bash vast_v1_pilot9_16_dec.sh status         the clock, the card, each run's last line
#   bash vast_v1_pilot9_16_dec.sh enc FILE NAME  a copy of a text file at /workspace/NAME.txt for reading through a
#                                                browser (runs of spaces as ~N~, empty lines as ~e~, sha256 last)
set -u
cd "$(dirname "$0")"
PY=/venv/main/bin/python
W=/workspace
SET=pilot9_w10_cfb
stamp() { date -u +"%Y-%m-%d %H:%M:%S UTC"; }
case "${1:-}" in
check)
  for n in 2 3 4 5 6 7 8 9 10; do
    f=desk_world$n.py
    echo "$f: $($PY -I -B -u $f check | tail -n 1)"
  done
  $PY -I -B -u circuit_v1_long.py check | tail -n 9
  $PY -I -B -u circuit_v1_chat.py check | tail -n 6
  $PY -I -B -u circuit_v1_real_look.py check | tail -n 6
  echo "$(stamp) the selftests ended"
  ;;
go)
  echo "$(stamp) pilot 9: arm CFB, new numbers at 0.002, a million numbers, 6000 updates of 64 x 256, picture world 10"
  $PY -I -B -u circuit_v1_long.py all --set $SET --arm CFB --lr 0.125 --own 0.00032 --new 0.002 \
    --numbers 1000000 --plan 6000x64x256 --seeds 1,2,3 --world 10 > $W/v1_$SET.log 2>&1
  grep -h "all ended" $W/v1_$SET.log
  echo "$(stamp) pilot 9: ended"
  ;;
look)
  echo "$(stamp) pilot 9: the look starts"
  $PY -I -B -u circuit_v1_real_look.py run --set $SET --arm CFB --seeds 1,2,3 > $W/v1_pilot9_look.log 2>&1
  tail -n 1 $W/v1_pilot9_look.log
  echo "$(stamp) pilot 9: the look ended"
  ;;
checkgo)
  echo "$(stamp) pilot 9: the selftests start"
  bash "$0" check > $W/v1_pilot9_check.log 2>&1
  texts=$(grep -c "^desk_world[0-9]*\.py: SELFTEST PASSED$" $W/v1_pilot9_check.log)
  three=$(grep -c "^selftest passed$" $W/v1_pilot9_check.log)
  bad=$(grep -c "FAIL\|Traceback\|Error" $W/v1_pilot9_check.log)
  echo "$(stamp) pilot 9: selftests: $texts of 9 texts passed, $three of 3 scripts passed, $bad lines with a failure or an error"
  if [ "$texts" -eq 9 ] && [ "$three" -eq 3 ] && [ "$bad" -eq 0 ]; then
    bash "$0" go
    if grep -q "0 with a non-zero return code" $W/v1_$SET.log && [ -f results/circuit_v1/$SET/digest.txt ]; then
      bash "$0" look
    else
      echo "$(stamp) pilot 9: a run did not end cleanly or there is no digest: the look is not started"
    fi
  else
    echo "$(stamp) pilot 9: NOT STARTED: the selftests did not all pass (see $W/v1_pilot9_check.log)"
  fi
  ;;
status)
  stamp
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
  for f in results/circuit_v1/$SET/logs/*.log; do
    [ -f "$f" ] && echo "$SET $(tail -n 1 "$f" | cut -c1-150)"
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
  echo "usage: bash vast_v1_pilot9_16_dec.sh check | go | look | checkgo | status | enc FILE NAME"
  ;;
esac
