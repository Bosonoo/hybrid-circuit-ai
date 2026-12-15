#!/bin/bash
# The second rented machine's queue after v1's runs (15 December 2026). Written by Claude (an AI assistant made by
# Anthropic). It waits for v1's three marked runs to end, then runs CL6's six marked runs and its digest.
# CL6's selftest on the card and its rate search are run before this, by hand, beside v1's runs
# (pass_marks_cl6_link_memory.txt, WHERE AND WHEN). Started as a file, never as a typed line:
#   nohup bash vast_chain_b_15_dec.sh > /workspace/chain_b.log 2>&1 &
set -u
cd "$(dirname "$0")"
PY=/venv/main/bin/python
W=/workspace
stamp() { date -u +"%Y-%m-%d %H:%M:%S UTC"; }
echo "$(stamp) waiting for v1's marked runs to end"
while pgrep -f "circuit_v1_long.py al[l]" > /dev/null; do sleep 30; done
echo "$(stamp) CL6's selftest on the card, now that it is free"
$PY -I -B -u circuit_lang6.py check > $W/cl6_check2.log 2>&1 || { echo "$(stamp) CL6's selftest FAILED: stopped"; exit 1; }
if [ ! -f results/circuit_lang6/rates.json ]; then
  echo "$(stamp) CL6's rate search (it had not been run)"
  $PY -I -B -u circuit_lang6.py pilot --jobs 4 > $W/cl6_pilot.log 2>&1
fi
echo "$(stamp) CL6's six marked runs"
$PY -I -B -u circuit_lang6.py all --jobs 6 > $W/cl6_all.log 2>&1
echo "$(stamp) the queue has ended"
