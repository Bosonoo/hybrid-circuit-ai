# Proposal: C2b, the circuit pointer on the layered two-gate engine (13 December 2026, 3:10 am)

Written by Claude (an AI assistant made by Anthropic) while the owner was away. **Not run.** Approved to be written,
not run: it needs the owner's word, and about USD 5 of Modal credit for seed 1.

## Why

- The v1 gate's third item is "C2 CP1: the circuit points". C2 (11-12 December) put the older circuit
  (`lane_bench.py`'s CircuitNet, all nodes linked to all) on `vision.py`'s 32 x 32 bench. Seed 1 reached 39% of
  targets within 2 s (mark 90%), stopped 3.0 px off (mark 1.0) and kept still in 60% of quiet stretches (mark 90%). It
  did not beat a plain guess.
- Since then the layered two-gate circuit (`layered.py`'s L2, and L2-dt) has passed every conversation mark at three
  seeds. Nobody has asked it to point.
- The working pointer is now Y8's PF eye on the 128 x 128 screen (93-97% of targets, about 0.5 px), and V9-V10 build
  on it. A circuit pointer should be tested there, against PF, not on the old bench.

## The network (arm PFC)

- Inputs: PF's lanes (2,048 periphery, 1,024 eye, the hand), turned into non-negative currents, since conductances
  cannot be negative: periphery counts / 4; the eye as plain brightness (not minus the background); the hand as four
  push-pull lanes (x, 1 - x, y, 1 - y). 3,076 input currents.
- Input nodes as in `layered.py` (RC followers with their own gate), rising gates only.
- Four layers as in `layered.py`'s L2, each gated only by the inputs and the layers below; two gates a node; log
  capacitances from 0.002 to 2 s. Width 144, so that the active trainable count (about 4.1M) matches PF's GRU (4.0M).
  With 3,076 inputs feeding every layer, the inputs hold most of the numbers; L2 for text has width 262 because its
  inputs are about 100 characters.
- No notebook and no copy path (nothing to recall).
- Output: three pairs of output nodes read as differences: move (logit), velocity x and y (VMAX x tanh), as C2.
- Four exact substeps a 20 ms tick, in practice and in tests (C2 mixed 2 and 4 in practice).
- One forward function for both stepping (one tick) and practice (512 ticks), using `layered.py`'s exact parallel
  scan, so that what is trained is exactly what is run. The state is kept as each node's distance from rest, so that
  vision_eye.py's practice can reset a stream by zeroing it.

## Practice and tests

- Y8's DAgger recipe and practice streams (3,000 updates of 32 streams x 512 ticks, the network driving with chance
  rising to 0.8 by update 1,000), with the circuit's own learning rates (`layered.py`'s 0.02 for the links, on Y8's
  cosine schedule), as C2 did.
- Y8's bench (200 streams of 30 s, seed 7) and V9's fresh streams (seeds 9-11), so it is compared with PF directly.

## Marks (seed 1 first; seeds 2 and 3 only if seed 1 passes CP1b)

- **CP1b (the circuit points):** V2 >= 90% of targets within 2 s, median stop error <= 1.0 px, V3 >= 85% (PF itself
  reaches 87-89% on V3, so 90% would judge the circuit by a mark the GRU misses).
- **CP2b (against the GRU):** V2 within 5 points of PF's on the same streams.
- Reported: time per update, the stop error while moving, behaviour at power-on, and every V9 screen condition.

Predictions: CP1b 35%, CP2b 25%. The old circuit failed by a long way; the layered one trains better, and here it
knows where its hand is (C2 had to work that out from the events), but the eye's 1,024 sharp lanes are a lot to
gate.

## What it would tell

- If it passes: the circuit can point, the v1 gate's third item is met, and a single circuit for talking and pointing
  is possible. Drawing (V10) could then be tried on it.
- If it fails as C2 did: the pointer stays a GRU in v1, and the circuit stays the text and hardware line. The
  combined model would then be two networks side by side rather than one.

## Cost and risks

- Speed: the layered scan is fast, but every layer reads all 3,076 inputs through rising gates, so each layer's
  gate signals are large (32 streams x 2,048 substeps x about 7,000 lanes). It will need `layered.py`'s
  checkpointing. Estimated 3-5 s an update on an L4, about 3-4 hours for seed 1: USD 4-5.
- The main risk is in the design, not the code: if the circuit fails, it may be the input currents or the width, not
  the circuit. A cheap probe first (300 updates, teacher driving, does the move loss fall like PF's?) would cost about
  USD 0.5 and catch a design that cannot learn at all.

## Note added 3:21 am: the cheap probe is running

The 300-update probe suggested above is running under its own pass marks (`pass_marks_c2b_probe.txt`, 3:15 am;
`vision_circuit_eye.py`). Its selftest passed on an L4 (16:19 UTC): running 6 ticks at once matches 6 single ticks to
6e-6, every node stays within 0-1 V, 4.11M active trainable numbers (PF's GRU 4.0M), peak memory 12 GB. It is slower
than estimated: about 13 s an update once the network drives (about 7 s of it is the practice loop asking the circuit
one tick at a time; the screen simulation takes about 3 s and learning about 3 s), so a full 3,000-update run would
take about 11 hours unless the one-tick step is made faster. The full seed 1 still waits for the owner.

## Note added 4:24 am: the probe's result

P1 and P2 pass: at update 300 the circuit's move loss is 1.14 times the GRU's at the same point of Y8's run, and its
velocity loss 1.07 times. P3 fails: 11.75 s an update (mark 8). So the design learns; it is slow. A full seed 1 as
written would take about 10 hours and USD 11; with a faster one-tick step (no scan padding), about half. See
`results/circuit_eye/README.txt`.
