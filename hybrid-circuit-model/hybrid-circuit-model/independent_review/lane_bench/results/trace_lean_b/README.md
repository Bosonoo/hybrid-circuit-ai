# C3b: a front end for the first ticks of a stroke

Written by Claude (an AI assistant made by Anthropic) on 14 December 2026. Pass marks:
`pass_marks_c3b_start_front.txt`, written at 11:20 UTC before the script. Script: `vision_trace_lean_b.py`.
Every figure here is from `digest.txt` in this folder or from the rented machine's log, as the pass marks' NOTE 2
records.

## Why it was run

C3 puts the hand on V10's drawing bench with pixels turned into lanes by small front ends. A diagnosis
(`c3_diag.py`) showed that on those lanes the hand sets off along the *end* of the path for 22% of rings, 42% of
squares and 59% of triangles. Those three shapes end a few pixels from where they start, so two clean branches of
guide lie beside the start, and the WAY front end often gives the wrong one. None of those strokes ends properly.

## What C3b adds

- **START**, one more small front end (5,618 weights). It looks at one frame, on the tick the pen first comes
  down on a fresh start square, and says which way the stroke sets off.
- **A hold**: for a stroke's first 5 pen-down ticks the "which way" lanes carry START's direction on the first
  tick, then WAY's whenever that is within 90 degrees of the hand's own heading.

Nothing else changes. No controller was trained.

## Result

| Mark | Asked for | Got | |
|---|---|---|---|
| F1: START points the right way on fresh start frames | 95% open shapes, 90% rings and squares, 70% triangles | 99.8-100% open shapes, 99.82% rings, 97.65% squares, 99.64% triangles | pass |
| F2: START beats WAY there on rings, squares, triangles | higher on each | WAY: 66.49%, 72.61%, 91.14% | pass |
| H: the hand-written controller starts and finishes | 75% of strokes | 70.19% (63.02% on C3's lanes) | fail |
| T: CH2's three toy-trained GRUs start and finish | 65% each | 62.49, 58.83, 63.24% (54.59, 53.22, 56.65% on C3's lanes) | fail |

Strokes lifted at the end by the hand-written controller, C3's lanes then C3b's: rings 69 then 86%, squares 41
then 71%, triangles 2 then 5%.

## What it means

START works: a single frame at the press does say which way a stroke sets off. Rings are mended and squares
mostly. Triangles are not, because the hold is too loose for them: on a triangle the end of the path leaves the
start only 60 degrees off the beginning, inside the 90 degrees the hold lets through, so 48% of triangles still
set off along the end. The pass marks fixed beforehand that the hold would not be redesigned tonight. A tighter
hold is the plain next step and has not been tried.

CH2's toy-trained circuits (L0 and LB) still do not lift their pens on these lanes (4-20% and 0% of strokes
finished), as on C3's.

## Files

- `digest.txt`: the nine toy-trained networks on C3b's lanes, and START's quality.
- On the rented machine only: the result files behind the digest, START's weights, and `diag/hand.txt`
  (the diagnosis on C3b's lanes).
