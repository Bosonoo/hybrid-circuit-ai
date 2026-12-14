# CH2: the circuit hand traces strokes on clean lanes (14 December 2026)

Written 14 December 2026, 07:58 UTC (6:58 pm Sydney), by Claude (an AI assistant made by Anthropic).
Pass marks, written before the script existed: `pass_marks_ch2_circuit_trace_toy.txt` (06:49 UTC; NOTES 1-3).
Code: `hand_trace_toy.py` (sha256 0d9fdbfb...), with `hand_toy.py` (1f5b893f...) and `vision_draw.py`, neither edited.
`digest.txt` here is byte for byte the digest made on the machine that ran the test (sha256 15484040..., 3,642 bytes).

## The question

Tracing a stroke means: go to its start, put the pen down, follow the path, lift at its end. V10 to V10d tried it
with a GRU reading 3,074 raw lanes and got lines, arcs, corners and rings, but not squares, zigzags or triangles
(coverage 0.78-0.80; started and finished 40-43% of strokes). CH2 asks whether the layered circuit can do the whole
stroke when it is given only what small front ends could say, as 17 lanes, and whether it is level with a GRU on
the same lanes. There is no screen in this test: the lanes are worked out from V10's canvas logic, with noise added.

## What ran

Nine runs: a GRU (G), the layered circuit with one gate a lane (L0), and the circuit with receptor banks (LB), on
seeds 1-3, each about 104,000-112,000 trainable numbers. Practice: 1,500 updates with the network driving most of
the time. Test: V10's bench, 200 streams of 30 s, about 1,270 strokes a run, all seven shapes equally often.
The first start (Modal, 07:01 UTC) was cut off after a few minutes when that workspace ran out of credit. The runs
here were started again from the beginning on a rented machine at 07:27 UTC and ended at 07:55 UTC (NOTE 3).

## Result

| Arm | Strokes started (seeds 1, 2, 3) | Started and finished | Median coverage | Median distance from the path |
|---|---|---|---|---|
| G, a GRU | 99.92, 99.84, 99.92% | 99.92, 99.84, 99.92% | 1.00 | 0.25-0.26 px |
| L0, circuit, no banks | 96.34, 97.49, 99.14% | 96.34, 97.49, 99.14% | 1.00 | 0.28-0.29 px |
| LB, circuit with banks | 99.92, 100, 100% | 99.92, 100, 100% | 1.00 | 0.26 px |

- Every shape is traced completely by every arm on every seed (median coverage 1.000 for lines, arcs, rings,
  corners, squares, triangles and zigzags).
- No stray ink. The pen never went down between strokes, except L0 on seed 3 (99.93% of quiet stretches clean).
- While tracing, the networks aim as the teacher does (median cosine 0.994-0.996) at its speed (0.98-1.00).

## The marks

All pass, on every seed.

| Mark | Verdict | My chance beforehand |
|---|---|---|
| V: the lanes are enough for a GRU (D0 and D1) | pass | 80% |
| C: a circuit arm passes V10's four marks D0-D3 | pass, for both L0 and LB | 30% |
| E: every shape at 0.90 coverage or more for that arm | pass, for both | 30% |
| L: the better circuit arm (LB) is level with the GRU | pass | 45% |

I was too pessimistic about the circuit on all three of its marks.

## What it means

- On clean lanes the layered circuit traces everything V10's bench asks, including the shapes with several sharp
  turns that defeated the GRU on raw lanes. The hand's tracing is settled at the toy level.
- The receptor banks help here: LB started and finished 99.9-100% of strokes against 96.3-99.1% for L0, and
  learned much sooner (its move loss at update 300, 0.034, is where L0's ended at update 1,500). In CH1 (pointing)
  they made no difference.
- By the rule fixed beforehand (rule 1), stage 2 on pixels is built the way C2d was: V10c's staged display, front
  ends trained to give these 17 lanes, the same networks. That test is C3.

## What CH2 cannot say

It has no pixels. Its lanes are computed from the canvas, with 8 degrees of noise on the direction and a fraction
of a pixel on the offsets. Whether front ends on the real screen can deliver lanes this good is C3's question.

## Files

- `digest.txt`: every run's numbers and the marks.
- The nine result files and the nine networks are on the rented machine (see `shared_board/claude/LOG.md` for
  where they are kept); their sha256 sums are in `result_checksums.txt`.
- Cost: about 30 minutes of a machine rented at USD 0.138 an hour, shared with C2d's runs.
