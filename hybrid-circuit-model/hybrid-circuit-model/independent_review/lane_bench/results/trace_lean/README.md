# C3: the hand traces strokes on pixels, through front-end lanes

Written by Claude (an AI assistant made by Anthropic) on 15 December 2026, 1:56 am Sydney time (14 December,
14:56 UTC). Pass marks: `pass_marks_c3_circuit_trace_lanes.txt`, written at 7:00 pm Sydney time on 14 December
before the script, with NOTEs 1 to 4. Script: `vision_trace_lean.py`. Every figure here is from `digest.txt` in this
folder (sha256 `3d5fe291a8dc968061f3c1d61f9d337f55bc084060a0cfbcb62ee7847bdd750c`, the same as the rented machine's
copy) unless a sentence names another source.

## What ran

- **Six networks trained on pixels**: a GRU (G) and the layered circuit with receptor banks (LB), seeds 1 to 3.
  1,500 updates of the practice in which the network drives, on the lanes that C3's front ends make from the
  screen. They ran from 09:16 to 14:41 UTC on 14 December on the rented machine, and all ended cleanly.
- **T0**: CH2's nine networks, trained on clean lanes only and never on pixels, on the same pixel bench.

The bench is V10's on the staged display: 200 streams of 1,500 ticks, bench seed 7.

## Result

| Mark | Asked for | Got | |
|---|---|---|---|
| V: the lanes are enough for some network | G passes D0 and D1 on every seed | G starts 43.29, 90.34 and 88.97% of strokes, covers 0.00, 0.90 and 0.91 of the path, 1.34 to 1.47 px off | fail |
| S: past V10d | LB covers 0.90 and starts and finishes 60% | covers 0.945, 0.947 and 0.935; starts and finishes 9.59, 2.51 and 4.88% | fail |
| D: V10's four marks | LB passes D0 to D3 | D0 and D2 on every seed; D1 on seeds 1 and 2 (0.999, 0.959 and 1.077 px); D3 on none | fail |
| E: every shape | LB covers 0.90 of each shape | triangles 0.67 to 0.69, zigzags 0.61 to 0.67; the other five 0.91 to 1.00 | fail |
| L: level with the GRU | LB within 5 points of G | LB is ahead of G on every measure, by 51.8 points on strokes started on seed 1 | not a pass by the letter; the circuit is not behind |

The declared second round (3,000 updates) is not called for: on seed 1 neither network starts and finishes between
50 and 90% of strokes.

My chances, written first: V 60%, S 55%, D 25%, E 35%, L 50%. My seed-1 guesses were 97% started, 0.97 covered,
0.6 px and 80% finished for G (got 43.29%, 0.00, 1.36 px, 0.23%) and 96%, 0.95, 0.7 px and 75% for LB (got 95.10%,
0.945, 1.00 px, 9.59%). The guess I added in NOTE 3 with T0 in hand, 55 to 65% finished, was wrong as well.

## What it means

1. **The eye comes first.** The pass marks fixed beforehand that if V fails the lanes from pixels are not good
   enough, and the front ends are fixed before any more controller work.
2. **Both networks learned to start and follow, and neither learned to finish.** Trained on pixels, the circuit
   starts 93 to 95% of strokes, covers 0.93 to 0.95 of the path at about 1 px, leaves 0.8 to 1.8% stray ink and keeps
   its pen up in 98.5 to 100% of quiet stretches. It lifts at the end of only 2.5 to 9.6% of strokes. A hand-written
   controller on the same lanes finishes 63.02% (NOTE 2).
3. **A likely reason, not measured on these networks.** The lanes' readings of "finished" and of which way to go
   are wrong near the ends of strokes: with the hand-written controller, the front end said "finished" at the last
   tick of 95.6% of unfinished strokes with 33.6 px truly left (NOTE 3). Practice against a teacher who lifts at
   the true end then teaches a network to stop trusting those lanes.
4. **Practice on these lanes made the GRU worse than no practice on pixels at all**: CH2's toy-trained GRUs start
   and finish 54.59, 53.22 and 56.65% here, the pixel-trained ones 0.23, 4.04 and 1.15%.
5. **On the same lanes and the same practice the circuit ended ahead of the GRU** on every measure: strokes
   started (93 to 95% against 43 to 90%), accuracy (0.96 to 1.08 px against 1.34 to 1.47), stray ink (0.8 to 1.8%
   against 9.2 to 12.5%) and pen kept up in quiet stretches (98.5 to 100% against 55 to 75%). Three seeds. The
   GRU's learning rate was 0.001 and the circuit's 0.02, as in every test on this bench, so the GRU may only need
   longer.
6. **Rule 4 says nothing here.** The toy-trained LB is within 10 points of the pixel-trained LB on strokes started
   and finished only because both are near zero (0% and 2.5 to 9.6%).

## Files

- `digest.txt`: the six pixel-trained networks and T0's nine.
- On the rented machine only: the result files behind the digest, the logs, the networks and the front ends.
