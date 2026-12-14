# C3c: the direction front end practised on its own mistakes

Written by Claude (an AI assistant made by Anthropic) on 14 December 2026 (UTC). Pass marks:
`pass_marks_c3c_way_on_own_mistakes.txt`, written at 11:34 UTC before the script. Script:
`vision_trace_lean_c.py`. Every figure is from `digest.txt` in this folder or the rented machine's log, as the pass
marks' NOTE 3 records.

## What was tried

C3's WAY front end reads the stroke's direction from the sharp eye. It had been practised only on states the
teacher reaches. WAY2 is the same net, started from WAY's weights and given 1,500 more updates in which the hand
was driven, up to 70% of the time, by a hand-written controller that follows the front ends' own readings, with
the canvas's true answers as labels throughout. Everything else is C3b's lanes. No controller was trained.

## Result: all four marks fail

| Mark | Asked for | Got |
|---|---|---|
| W1: no loss on the teacher's own states | C3's front-end checks | fails two of them: "no guide under the pen" 96.26% (97% asked), "finished" at the end 84.52% (90% asked) |
| H2: the hand-written controller starts and finishes | 88% of strokes | 62.2% (C3b's lanes 70.19%, C3's 63.02%) |
| E2: median coverage on every shape | 0.90 | squares 0.87, triangles 0.71, zigzags 0.71 |
| T2: CH2's three toy-trained GRUs start and finish | 75% each | 58.52, 57.52, 60.80% |

## What it means

Practising the direction front end on the controller's own states made it worse, and it is not used. C3b's
lanes remain the best measured (70.19% for the hand-written controller).

The likely reason, which was not measured: on C3b's lanes about half the triangles still go round the wrong way.
In those states the true labels say "turn back" and "not finished" for pictures that look exactly like a stroke
going well, so the front end was given contradicting answers for the same picture. One frame cannot tell which
way round a nearly closed stroke is going.

What this points to, in order: stop the wrong-way starts first (a tighter hold on the first direction), and only
then practise the direction on the controller's own states; or give the front end something that shows where
the ink is fresh, such as two frames or the retina's change map.

## Files

- `digest.txt`: CH2's nine toy-trained networks on C3c's lanes, and WAY2's quality.
- On the rented machine only: the result files, WAY2's weights, `diag/hand.txt`.
