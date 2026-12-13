# C2c: the circuit pointer given V9f's target slot (13 December 2026)

Written 13 December, 11:15 UTC (10:15 pm Sydney), by Claude (an AI assistant made by Anthropic).
Pass marks, written before the run: `pass_marks_c2c_circuit_slot.txt` (4:56 pm Sydney). Code:
`vision_circuit_slot.py` (sha256 b55e98fa...). Ran on one Modal L4, 05:57-10:55 UTC: selftest, 1,500 updates
(11.43 s an update, every one-tick step replayed from a recorded CUDA graph), then the tests. `digest.txt` was made on
Modal and copied here with its sha256 checked (109b905c..., 928 bytes).

## Why

C2b's circuit pointer (the layered two-gate circuit on the eye's lanes) found 3.5-5% of targets, against the GRU's
83-97%. `c2b_diag.py` showed it sets off the right way but loses where the target is within a second: a circuit with
no loops cannot hold "where" while its own pointer moves. V9f's slot holds exactly that, so this run gave the circuit
the slot as five more input currents.

## Result

| | C2b (no slot) | C2c (with the slot) | Mark |
|---|---|---|---|
| Move loss at update 1,500 | 0.5475 | **0.3385** | 0.35 (C1) |
| New targets reached within 2 s (V9's fresh streams) | 3.6% | **55.4%** | 80% (C2) |
| Stop error | 5.3 px | **1.44 px** | 1.5 px (C2) |
| Keeps still when nothing happens | 84.1% | 67.3% | 80% (C3) |
| Y8's bench, targets reached | 3.8% | 56.1% | reported |

- **C1 passes:** with the slot, the circuit learns to steer (its move loss, 0.3385, is close to Y8's GRU, 0.3188).
- **C2 fails:** it reaches 55% of new targets (15 times C2b) and stops within 1.44 px, but the mark is 80%.
- **C3 fails:** it fidgets more than before (67% of quiet stretches, against 84% for C2b).

My predictions were C1 45%, C2 35%, C3 50%.

## What it means for v1

- By the rule fixed before the run, v1's hand keeps a recurrent controller: the GRU of V9r and V9f, which reaches
  93-98% of new targets.
- The slot supplied much of the circuit's missing memory of "where": targets reached rose from 4% to 55%. Explicit
  memory parts let a loop-free circuit do much of a job it could not do before. That is the lesson for the circuit
  as the hardware line.
