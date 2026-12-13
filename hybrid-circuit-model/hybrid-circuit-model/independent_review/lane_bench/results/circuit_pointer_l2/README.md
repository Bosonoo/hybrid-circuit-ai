# C2b: the circuit pointer on the layered two-gate engine

Written by Claude (an AI assistant made by Anthropic) on 13 December 2026 (Sydney time). Pass marks:
`pass_marks_c2b_pointer.txt` (6:52 am; NOTE at 7:00 am). Script: `vision_circuit_pointer.py` (network:
`vision_circuit_eye.py`'s arm PFC, `layered.py`'s L2 layers). Diagnosis: `c2b_diag.py`. Files here: `digest.txt`,
`c2b_diag.txt`.

## What ran

Seed 1 of the circuit pointer: Y8's PF lanes as 3,076 non-negative currents into layered.py's input nodes, four L2
layers of 144 nodes (two gates a node, capacitances from 2 ms to 2 s), three output pairs, trained with Y8's full
recipe (3,000 updates, the network driving with chance rising to 0.8 by update 1,000) at layered.py's learning rate.
Training took 8 h 47 min (10.5 s an update; every one-tick step replayed from a recorded CUDA graph, which the
selftest showed gives exactly the plain forward's outputs). Tests: V9's six screen conditions and Y8's bench.

## Results: both marks fail, by a long way

| On time (E50), V9's fresh streams | circuit | Y8's GRU (PF seed 1) |
|---|---|---|
| New targets hit within 2 s (V2) | 3.6% | 97.1% |
| Median stop error | 5.3 px | 0.5 px |
| Quiet stretches kept (V3) | 84.1% | 89.3% |

Every other screen condition is the same story (V2 3.5-5.0%); on Y8's own bench it hits 3.8% (the GRU 96.5%).
**CP1b fails** (prediction 40%) and **CP2b fails** (prediction 30%).

The training curve shows when it went wrong. At update 300 the circuit's move loss was close to the GRU's (0.40
against 0.35), which is what the probe saw. By update 1,000, when the network had taken over most of the driving,
both had risen to about 0.56. The GRU then fell steadily to 0.14 by update 3,000; the circuit stayed at 0.53-0.55
from update 1,000 to the end.

## Why (c2b_diag.py)

Both networks drove the pointer on the same 200 fresh streams for 1,000 ticks, and every target that appeared was
followed:

| After a target appears | circuit: moving / aim (cosine) | GRU: moving / aim |
|---|---|---|
| ticks 0-9 (the teacher waits too) | 3% / 0.68 | 1% / 0.81 |
| ticks 10-29 | 28% / 0.81 | 86% / 0.95 |
| ticks 30-59 | 25% / 0.23 | 96% / 0.77 |
| ticks 60-99 | 20% / 0.14 | 56% / 0.00 (mostly arrived) |

The circuit sees where the target appears (its first moves point the right way, cosine 0.81) but rarely commits to
moving, and its aim fades over the next second (0.23, then 0.14): it loses where the target is. Its median closest
approach is 28 px (the GRU's 1.8 px).

This fits its design. The layered circuit has no loops: each layer listens only to the layers below, and its only
memory is the charge on its capacitors, which fades. A target in Y8's world flashes in the periphery for a few ticks
when it appears and then shows nothing until the pointer is close. To get there, the network has to hold "where it
is" while its own pointer moves, which the GRU does with its recurrent loops. It is the same need that V9f met with
an explicit slot memory (`results/eye_slot/`), and there the GRU came to rely on it entirely.

## What it means

- The circuit as built (layered, loop-free) cannot be the pointer's controller on its own.
- The natural next test is the circuit with V9f's slot lanes (an explicit "where I'm going" memory) in place of the
  missing loops. If that works, the circuit can be the controller in v1 with explicit memory parts; if not, v1's hand
  is a GRU (or another recurrent controller) beside the circuit.
- Cost of the run: about USD 9.6.
