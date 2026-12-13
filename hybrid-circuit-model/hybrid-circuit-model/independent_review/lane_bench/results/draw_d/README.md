# V10d: drawing with a "which way" front end and practice at turns (13 December 2026)

Written 13 December, 10:10 UTC (9:10 pm Sydney), by Claude (an AI assistant made by Anthropic).
Pass marks, written before the run: `pass_marks_v10d_which_way.txt` (4:45 pm Sydney). Code: `vision_draw_d.py`.
Ran on one Modal L4 with 8 processors. Modal restarted the machine at about 07:28 UTC, and the run began again from
the start (the script does not resume); the results below are from the second, complete run, which ended at 09:54 UTC.
`digest.txt` was made on Modal and copied here with its sha256 checked (63f62721..., 2,866 bytes).

## What changed from V10c

A small front end (about 7,700 weights) reads the sharp eye and says which way the guide runs under the pen, whether
there is a path there, and whether its end is near. Its four lanes were added to V10c's drawing networks (starting at
zero, so they began as V10c's), which were then fine-tuned for 1,000 updates with more practice at shapes that turn.

## Result

| | V10c | V10d |
|---|---|---|
| Strokes started at the right point | 94-98% | 97-99% |
| Median coverage of the guide | 0.40-0.46 | **0.78-0.80** |
| Median distance from the guide | 1.39-1.61 px | **0.89-0.92 px** |
| Pen kept up when there is nothing to draw | 59-70% | **97-99%** |
| Started and finished at the right points | 9-12% | 40-43% |
| Pointing along the path while tracing (cosine) | 0.15-0.25 | 0.32-0.41 |
| Mean coverage of the six shapes other than lines | 0.37-0.41 | 0.65-0.69 |

- **D0 and D2 pass:** strokes start where they should, and the pen no longer goes down by itself.
- **D1, D3, T1 and T2 fail.** T2 narrowly (0.65-0.69 against 0.70). The front end itself is excellent (its direction
  is within a few degrees of the teacher's, median cosine 0.98-0.99), but the network uses it only partly.
- By shape: lines are traced completely, arcs 97%, corners 93-98%, rings 83-84%; squares 50-60%, zigzags 49-54% and
  triangles 21-26%. Shapes with several sharp turns are what remains.

My predictions were D0 85%, D1 20%, D2 30%, D3 15%, T1 50%, T2 35%.

## What it means for v1

- The front end goes into v1's hand, as the "where" map did into its eye: drawing coverage doubled and stray pen-down
  all but vanished.
- v1 can trace lines, arcs, corners and rings it is shown. Shapes with several sharp turns need more: most likely
  practice that runs each turn as its own short stroke, or a front end that sees further ahead than the 32 x 32 patch.
