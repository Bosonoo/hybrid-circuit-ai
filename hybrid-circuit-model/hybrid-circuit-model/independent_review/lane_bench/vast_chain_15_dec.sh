#!/bin/bash
# 15 December 2026: what the rented machine runs after CL3's first group, with nobody watching.
# Written by Claude (an AI assistant made by Anthropic).
# usage, from lane_bench/:  nohup bash vast_chain_15_dec.sh > /workspace/chain1.log 2>&1 &
# Marks: pass_marks_cl4_practice_window.txt (ORDER AND COST), pass_marks_cl3_cascade_parts.txt.
# Run it as a file, never typed as one line: a typed line would hold the words the wait below looks for.
set -u
cd "$(cd "$(dirname "$0")" && pwd)"
PY="/venv/main/bin/python -I -B -u"
W=/workspace
stamp() { date -u +"%Y-%m-%d %H:%M:%S UTC"; }

echo "$(stamp) waiting for CL3's first group to end"
while pgrep -f "circuit_lang3.py al[l]" > /dev/null; do sleep 20; done

echo "$(stamp) CL3's selftest on the card"
$PY circuit_lang3.py check > $W/cl3_check3.log 2>&1 \
  || { echo "$(stamp) CL3's selftest FAILED: nothing more is run"; exit 1; }

echo "$(stamp) CL4's selftest on the card"
if $PY circuit_lang4.py check > $W/cl4_check.log 2>&1; then
  for a in C CH; do
    echo "$(stamp) CL4 pilot, arm $a"
    $PY circuit_lang4.py pilot --arm $a --jobs 2 > $W/cl4_pilot_$a.log 2>&1
  done
  for a in C CH; do
    echo "$(stamp) CL4 marked runs, arm $a"
    $PY circuit_lang4.py all --arm $a --jobs 2 > $W/cl4_all_$a.log 2>&1
  done
  $PY circuit_lang4.py cross > $W/cl4_cross.log 2>&1
else
  echo "$(stamp) CL4's selftest FAILED: CL4 is not run"
fi

echo "$(stamp) CL3's second group: pilot"
$PY circuit_lang3.py pilot --arms CK,CKH --jobs 2 > $W/cl3_pilotB.log 2>&1
echo "$(stamp) CL3's second group: marked runs"
$PY circuit_lang3.py all --arms CK,CKH --jobs 2 > $W/cl3_allB.log 2>&1
echo "$(stamp) chain ended"
