#!/bin/bash
# C2d and CH2 on one rented machine (14 December 2026). Written by Claude (an AI assistant made by Anthropic).
# usage, from anywhere:  bash vast_run_14_dec.sh setup | ch2 | c2d | status | pack
# Marks: pass_marks_c2d_circuit_pointer_lanes.txt, pass_marks_ch2_circuit_trace_toy.txt (their NOTE 3 says why here).
set -u
LB="$(cd "$(dirname "$0")" && pwd)"
cd "$LB"
VENV=/workspace/venv
PY="$VENV/bin/python -I -B -u"
mkdir -p logs_vast
stamp() { date -u +"%Y-%m-%d %H:%M:%S UTC"; }

case "${1:-}" in
setup)
  python3 -m venv "$VENV" && "$VENV/bin/pip" -q install --upgrade pip \
    && "$VENV/bin/pip" -q install numpy "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu \
         --extra-index-url https://pypi.org/simple \
    && "$VENV/bin/python" -c "import sys, torch, numpy; print('python', sys.version.split()[0], 'torch', torch.__version__, 'numpy', numpy.__version__)"
  echo "cores $(nproc)"; free -g | sed -n 2p
  sha256sum hand_toy.py vision_circuit_lean.py hand_trace_toy.py
  ;;
ch2)
  echo "=== $(stamp) CH2 selftest" > logs_vast/ch2_check.log
  $PY hand_trace_toy.py check --threads 2 >> logs_vast/ch2_check.log 2>&1 \
    || { echo "=== $(stamp) CH2 selftest failed: nothing trained" >> logs_vast/ch2_check.log; exit 1; }
  for s in 1 2 3; do for a in G L0 LB; do
    f=logs_vast/ch2_${a}_s$s.log
    ( echo "=== $(stamp) start" > $f
      $PY hand_trace_toy.py run --arm $a --seed $s --updates 1500 --threads 2 >> $f 2>&1
      echo "=== $(stamp) rc=$?" >> $f ) &
  done; done
  wait
  $PY hand_trace_toy.py digest > logs_vast/ch2_digest.log 2>&1
  ;;
c2d)
  f=logs_vast/c2d_fronts_check.log
  echo "=== $(stamp) front ends, then the selftest" > $f
  ( $PY vision_circuit_lean.py fronts --threads 16 && $PY vision_circuit_lean.py check --threads 16 ) >> $f 2>&1 \
    || { echo "=== $(stamp) C2d selftest failed: no controller started" >> $f; exit 1; }
  echo "=== $(stamp) selftest passed: the 18 controllers start" >> $f
  for s in 1 2 3; do for wa in "PIX G" "PIX L0" "PIX LB" "PIXF G" "PIXF LB" "PIXF LBH"; do
    set -- $wa
    g=logs_vast/c2d_${1}_${2}_s$s.log
    ( echo "=== $(stamp) start" > $g
      $PY vision_circuit_lean.py train --world $1 --arm $2 --seed $s --updates 1500 --threads 2 >> $g 2>&1
      echo "=== $(stamp) rc=$?" >> $g ) &
  done; done
  wait
  $PY vision_circuit_lean.py digest > logs_vast/c2d_digest.log 2>&1
  ;;
status)
  stamp; uptime
  for f in logs_vast/*.log; do
    echo "$(basename $f .log): $(grep -a 'update\|SELFTEST\|rc=\|trained\|E50\|seed7\|marks\|failed\|Error' $f | tail -n 1 | cut -c1-230)"
  done
  ;;
pack)
  tar czf /workspace/claude_results_14_dec.tgz results/circuit_lean results/hand_trace_toy logs_vast 2>/dev/null
  ls -la /workspace/claude_results_14_dec.tgz; sha256sum /workspace/claude_results_14_dec.tgz
  ;;
*)
  echo "usage: bash vast_run_14_dec.sh setup | ch2 | c2d | status | pack"
  ;;
esac
