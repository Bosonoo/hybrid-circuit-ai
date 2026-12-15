#!/bin/bash
# 15 December 2026: the first rented machine's queue from CL7 on. Written by Claude (an AI assistant made by
# Anthropic). It takes over from vast_chain_15_dec.sh, which is stopped before CL4 ends: CL4's own runs carry on.
# Marks: pass_marks_cl7_links_that_loop.txt (WHERE, ORDER AND COST); CL5's and CL3's as they were.
# usage, from lane_bench/:  nohup bash vast_chain3_15_dec.sh [JOBS] > /workspace/chain3.log 2>&1 &
# Run it as a file, never typed as one line: a typed line would hold the words the wait below looks for.
set -u
cd "$(cd "$(dirname "$0")" && pwd)"
PY="/venv/main/bin/python -I -B -u"
W=/workspace
JOBS="${1:-3}"
stamp() { date -u +"%Y-%m-%d %H:%M:%S UTC"; }

echo "$(stamp) waiting for CL4's marked runs to end"
while pgrep -f "circuit_lang4.py al[l]" > /dev/null; do sleep 20; done

echo "$(stamp) CL7's selftest on the card"
if $PY circuit_lang7.py check > $W/cl7_check.log 2>&1; then
  echo "$(stamp) CL7's nine marked runs, $JOBS at a time at most (CFB first)"
  $PY circuit_lang7.py all --arms CFB,CFL,CFR --jobs "$JOBS" > $W/cl7_all.log 2>&1
else
  echo "$(stamp) CL7's selftest FAILED: CL7 is not run"
fi

echo "$(stamp) CL5's selftest on the card"
if $PY circuit_lang5.py check > $W/cl5_check.log 2>&1; then
  echo "$(stamp) CL5 pilot"
  $PY circuit_lang5.py pilot --jobs 3 > $W/cl5_pilot.log 2>&1
  echo "$(stamp) CL5 marked runs"
  $PY circuit_lang5.py all --jobs 3 > $W/cl5_all.log 2>&1
else
  echo "$(stamp) CL5's selftest FAILED: CL5 is not run"
fi

echo "$(stamp) CL3's second group: pilot"
$PY circuit_lang3.py pilot --arms CK,CKH --jobs 2 > $W/cl3_pilotB.log 2>&1
echo "$(stamp) CL3's second group: marked runs"
$PY circuit_lang3.py all --arms CK,CKH --jobs 2 > $W/cl3_allB.log 2>&1
echo "$(stamp) chain ended"
