#!/bin/bash
# C2d and CH2 on one rented machine (14 December 2026). Written by Claude (an AI assistant made by Anthropic).
# usage, from anywhere:  bash vast_run_14_dec.sh setup | ch2 | c2d | c3fronts | c3toy | c3 | c3b | c3c | ch3 | ch3rerun | enc | brief | status | pack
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
c3fronts)
  f=logs_vast/c3_fronts_check.log
  echo "=== $(stamp) the way front end, then the selftest" > $f
  ( $PY vision_trace_lean.py fronts --threads 4 && $PY vision_trace_lean.py check --threads 4 ) >> $f 2>&1
  echo "=== $(stamp) rc=$?" >> $f
  ;;
c3toy)
  for a in LB G L0; do for s in 1 2 3; do
    g=logs_vast/c3toy_${a}_s$s.log
    echo "=== $(stamp) start" > $g
    $PY vision_trace_lean.py toy --arm $a --seed $s --threads 2 >> $g 2>&1
    echo "=== $(stamp) rc=$?" >> $g
  done; done
  $PY vision_trace_lean.py digest > logs_vast/c3_digest.log 2>&1
  ;;
c3)
  grep -q "SELFTEST PASSED" logs_vast/c3_fronts_check.log \
    || { echo "=== $(stamp) C3's selftest has not passed: no controller started" >> logs_vast/c3_fronts_check.log; exit 1; }
  for s in 1 2 3; do for a in G LB; do
    g=logs_vast/c3_${a}_s$s.log
    ( echo "=== $(stamp) start" > $g
      $PY vision_trace_lean.py train --arm $a --seed $s --updates 1500 --threads 2 >> $g 2>&1
      echo "=== $(stamp) rc=$?" >> $g ) &
  done; done
  wait
  $PY vision_trace_lean.py digest > logs_vast/c3_digest.log 2>&1
  ;;
ch3|ch3rerun)
  u=1500; t=ch3
  if [ "$1" = ch3rerun ]; then u=4500; t=ch3r; fi
  if [ "$1" = ch3 ]; then
    echo "=== $(stamp) CH3 selftest" > logs_vast/ch3_check.log
    $PY hand_wish_toy.py check --threads 2 >> logs_vast/ch3_check.log 2>&1 \
      || { echo "=== $(stamp) CH3 selftest failed: nothing trained" >> logs_vast/ch3_check.log; exit 1; }
  fi
  for s in 1 2 3; do for a in G L0 LB; do
    f=logs_vast/${t}_${a}_s$s.log
    ( echo "=== $(stamp) start" > $f
      $PY hand_wish_toy.py run --arm $a --seed $s --updates $u --threads 2 >> $f 2>&1
      echo "=== $(stamp) rc=$?" >> $f ) &
  done; done
  wait
  $PY hand_wish_toy.py digest > logs_vast/${t}_digest.log 2>&1
  for a in LB G; do $PY hand_wish_toy.py show --arm $a --seed 1 --updates $u >> logs_vast/${t}_digest.log 2>&1; done
  ;;
c3b)
  echo "=== $(stamp) C3b: START front end, selftest, hand-written controller, toy networks" > logs_vast/c3b.log
  $PY vision_trace_lean_b.py fronts --threads 4 >> logs_vast/c3b.log 2>&1 || exit 1
  $PY vision_trace_lean_b.py check >> logs_vast/c3b.log 2>&1 \
    || { echo "=== $(stamp) C3b selftest failed" >> logs_vast/c3b.log; exit 1; }
  $PY c3_diag.py --variant b > logs_vast/c3b_diag_hand.log 2>&1
  grep SUMMARY logs_vast/c3b_diag_hand.log >> logs_vast/c3b.log
  for a in G L0 LB; do
    ( for s in 1 2 3; do $PY vision_trace_lean_b.py toy --arm $a --seed $s >> logs_vast/c3b_toy_$a.log 2>&1; done ) &
  done
  wait
  $PY vision_trace_lean_b.py digest > logs_vast/c3b_digest.log 2>&1
  echo "=== $(stamp) rc=0" >> logs_vast/c3b.log
  ;;
c3c)
  echo "=== $(stamp) C3c: WAY2 front end, selftest, hand-written controller, toy networks" > logs_vast/c3c.log
  $PY vision_trace_lean_c.py fronts --threads 4 >> logs_vast/c3c.log 2>&1 || exit 1
  $PY vision_trace_lean_c.py check >> logs_vast/c3c.log 2>&1 \
    || { echo "=== $(stamp) C3c selftest failed" >> logs_vast/c3c.log; exit 1; }
  $PY c3_diag.py --variant c > logs_vast/c3c_diag_hand.log 2>&1
  grep SUMMARY logs_vast/c3c_diag_hand.log >> logs_vast/c3c.log
  for a in G L0 LB; do
    ( for s in 1 2 3; do $PY vision_trace_lean_c.py toy --arm $a --seed $s >> logs_vast/c3c_toy_$a.log 2>&1; done ) &
  done
  wait
  $PY vision_trace_lean_c.py digest > logs_vast/c3c_digest.log 2>&1
  echo "=== $(stamp) rc=0" >> logs_vast/c3c.log
  ;;
enc)
  # bash vast_run_14_dec.sh enc <file> <name>: a copy of a text file at /workspace/<name>.txt for reading through
  # a browser, with runs of spaces and empty lines made visible (~N~ and ~e~) and the file's sha256 as last line
  $PY - "$2" > /workspace/$3.txt <<'PYEOF'
import re
import sys
t = open(sys.argv[1]).read()
assert "~" not in t and t.endswith("\n")
print("\n".join("~e~" if ln == "" else re.sub(r"^ +| {2,}| +$", lambda m: "~%d~" % len(m.group()), ln)
                for ln in t.split("\n")[:-1]))
PYEOF
  sha256sum "$2" | cut -c1-64 >> /workspace/$3.txt
  ;;
brief)
  stamp
  for t in c2d c3 c3toy ch3 ch3r; do
    ls logs_vast/${t}_*_s?.log > /dev/null 2>&1 || continue
    ups=$(for f in logs_vast/${t}_*_s?.log; do grep -a -o 'update *[0-9]*/' $f | tail -n 1 | tr -dc '0-9\n'; done | sort -n | tr '\n' ' ')
    echo "$t: $(ls logs_vast/${t}_*_s?.log | wc -l) runs; ended $(grep -l 'rc=' logs_vast/${t}_*_s?.log | wc -l), of them rc=0 $(grep -l 'rc=0' logs_vast/${t}_*_s?.log | wc -l); updates: $ups"
  done
  tail -n 2 logs_vast/c3_fronts_check.log 2>/dev/null | cut -c1-200
  ;;
status)
  bash "$0" brief > /workspace/brief.txt 2>&1
  stamp; uptime
  for f in logs_vast/*.log; do
    echo "$(basename $f .log): $(grep -a 'update\|SELFTEST\|rc=\|trained\|E50\|seed7\|marks\|failed\|Error' $f | tail -n 1 | cut -c1-230)"
  done
  ;;
pack)
  tar czf /workspace/claude_results_14_dec.tgz results/circuit_lean results/hand_trace_toy results/trace_lean \
    results/hand_wish_toy results/trace_lean_b results/trace_lean_c logs_vast \
    2>/dev/null
  ls -la /workspace/claude_results_14_dec.tgz; sha256sum /workspace/claude_results_14_dec.tgz
  ;;
*)
  echo "usage: bash vast_run_14_dec.sh setup | ch2 | c2d | c3fronts | c3toy | c3 | c3b | c3c | ch3 | ch3rerun | enc | brief | status | pack"
  ;;
esac
