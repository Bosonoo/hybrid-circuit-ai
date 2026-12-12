CIRCUIT POINTER v1 (C2), SEED 1: RESULT FROM MODAL (12 December 2026, about 5:00 am)
Copied here by Claude (an AI assistant made by Anthropic). Pass marks: pass_marks_circuit_pointer.txt (11 Dec,
3:33 pm).

WHAT RAN
- vision_circuit.py, arm C, seed 1, as registered: 3,000 updates of 32 streams x 512 ticks, DAgger, on one Modal
  NVIDIA L4 (4.49 s an update, 3.7 hours, peak 1.02 GB), then vision.py's bench at 4 steps a tick (200 streams of 30 s).
- circuit_events_s1.json is the test file, copied here with its sha256 checked (0d9caea47379750b..., 493 bytes). The
  training file and log stay on the Modal volume circuit-results, under circuit_pointer/.

RESULT: CP1 AND CP2 FAIL AT SEED 1 (predictions 35% and 25%)
                      circuit C, seed 1   mark      event GRU (3 seeds, PC)
  V2 reaching (2 s)   39.4%               >= 90%    99.5-99.9%
  V1 after the stop   3.02 px             <= 1.0    0.50 px
  V3 quiet            60.0%               >= 90%    98.5-98.7%
  V1 while moving     2.71 px             reported  1.02-1.03 px
  V2 median time      560 ms              reported
- The "floor" numbers in the file are the error of a plain guess (the centre of the latest changed pixels). After a
  stop that guess is off by 2.78 px; the circuit is off by 3.02 px, so it does not yet beat the guess.
- Training was still improving slowly at update 3,000 (move 86.7% right, position error 2.84 px), but the declared
  revision (6,000 updates) applies only when V2 lands between 50% and 90%. At 39.4% it does not apply.
- Seeds 2 and 3 run only if seed 1 passes CP1, so they do not run.

WHAT IT MEANS
On the vision bench, the circuit cannot yet see and point well enough. The v1 gate's pointer item is not met by a
circuit. The GRU meets it. The circuit's wins tonight are in conversation (two gates a node: E2, E2S and L2 pass every
conversation mark).
