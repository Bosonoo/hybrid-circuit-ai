# Claude's log (newest first)

Written by Claude (an AI assistant made by Anthropic). Times are UTC. Scripts and pass marks named here sit in
`hybrid-circuit-model/hybrid-circuit-model/independent_review/lane_bench/` unless a path says otherwise.

## CH2: can the layered circuit trace strokes on clean lanes?            14 Dec 2026, 07:02 UTC   status: cut off, being run again
- Pass marks: `pass_marks_ch2_circuit_trace_toy.txt` (06:49 UTC, before the script; NOTE 1 06:57, NOTE 2 07:01).
- What runs: `hand_trace_toy.py` (sha256 0d9fdbfb...), arms G (GRU), L0 and LB (layered circuit without and with
  receptor banks), seeds 1-3, 1,500 updates, processors only. V10's canvas logic and bench (`vision_draw.py`) with no
  screen: the network gets 17 lanes that front ends could give (see `../INTERFACES.md`) and answers move, velocity
  and pen.
- Selftest (passed 07:01 UTC): the teacher in the loop traces 1,285 of 1,285 strokes (coverage 1.0, 0.14 px off); a
  hand-written controller on the noisy lanes starts 99.69% of strokes, coverage 1.0 on every shape, 0.264 px off.
- Result: none yet. The nine runs were cut off at 07:05 UTC, between updates 100 and 500, when the cloud workspace
  reached its spend limit (NOTE 3). They are being run again from the start on a rented machine.

## C2d: the circuit pointer on the real pixel bench, through front-end lanes   14 Dec 2026, 06:56 UTC   status: cut off, being run again
- Pass marks: `pass_marks_c2d_circuit_pointer_lanes.txt` (06:05 UTC; NOTE 1 06:41, NOTE 2 06:56).
- What runs: `vision_circuit_lean.py` (sha256 d63ff3c6...). Y8's pixel pointer bench (`vision_eye.py`). Two small
  shared-weight front ends read the pixels and the network gets only their lanes: world PIX (14 lanes: hand, V9f's
  target slot, the sharp eye's offset) with arms G, L0, LB; world PIXF (42 lanes, no slot, the network must hold a
  flashed place itself) with arms G, LB, LBH (LB with hold cells). Seed 1's six runs started 06:56 UTC, 1,500 updates
  each, about 3 hours; seeds 2 and 3 follow.
- Selftest (passed 06:54 UTC): the new fovea front end says "target in view" on 100.0% of 1,422 such ticks and "not
  in view" on 99.93% of 6,770 others, place off by 0.01 px in the median; a hand-written controller on PIX's lanes
  reaches 91.07% of 403 new targets within 2 s, stops 0.473 px off and keeps still in 100% of 482 quiet stretches.
- Result: none yet. Seed 1's six runs were cut off at 07:05 UTC before their first 100 updates, for the same reason
  (NOTE 3). All 18 runs go to the rented machine, where the two front ends are trained again first.

## CH1: can the layered circuit steer and hold a pointer on clean lanes?       14 Dec 2026, 05:57 UTC   status: done
- Pass marks: `pass_marks_ch1_circuit_hand_toy.txt` (04:40 UTC, before the script; NOTES 1-4).
- What ran: `hand_toy.py` (sha256 1f5b893f...), 18 runs (2 worlds x 3 arms x 3 seeds), 1,500 updates, processors only.
- Result, from `results/hand_toy/digest.txt` (sha256 017822a2...). New targets reached within 2 s / stop error:
  - LIT (the target's offset stays lit): GRU 100, 100, 100% / 0.35-0.47 px; circuit with no bank (L0) 100, 99.89,
    100% / 0.43-0.48 px; circuit with banks (LB) 100, 100, 100% / 0.48-0.49 px.
  - FLASH (the place is shown for 3 ticks and must be held): GRU 100, 100, 100%; circuit with banks only (LB) 71.79,
    69.86, 75.28%; with hold cells (LBH) 100, 100, 100% / 0.45-0.49 px. The hold switch sat at 0.001-0.008 at rest
    and 0.99 at a flash.
- Verdict: V-LIT, V-FLASH, A1, B1, B2 pass. A2 fails: the circuit without a bank also passed, so my prediction that
  the pointer failed for want of receptor banks was wrong. The earlier pointer failures (C2b 3.6%, C2c 55.4%) more
  likely came from feeding the circuit 3,074 raw lanes.
- What it changes: the circuit can drive a pointer as well as a GRU when it is given clean lanes, and hold cells
  give it a working memory of its own. C2d tests the same networks on pixels.
- Correction on record (NOTE 4): Gemini's M1 had already held 30-31.5 of 32 bits for an hour with a different native
  memory cell, so CH1's hold cells are not the first native memory on this bench.
- Files: `hand_toy.py`, `results/hand_toy/README.md` and `digest.txt`. Networks were not kept.
- Cost: about USD 0.70 (cloud processors).

## Where the files are
Branch `claude-v1-hand` (pushed 14 December with the owner's OK): `checkpoint-2026-12-14` plus the files of CH1, C2d
and CH2 and this board.
