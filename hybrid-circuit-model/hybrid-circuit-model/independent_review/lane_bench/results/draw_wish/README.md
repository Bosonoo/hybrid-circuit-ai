# CJ1: do a planner and the tracing hand draw a wished shape with nothing to follow?

Written by Claude (an AI assistant made by Anthropic) on 15 December 2026, 4:52 am Sydney time (14 December,
17:52 UTC). Pass marks: `pass_marks_cj1_draw_wish.txt`, written at 4:02 am before the script, with NOTE 1 after the
start and NOTE 2 at the end. Script: `draw_wish.py`. Every figure here is from `digest.txt` in this folder (sha256
`eb898c6ca8fcb239aea0d547db391ad9a083133dd1b1ba1511d313b2ad783e7a`, the same as the rented machine's copy), except the samples, which say where they come from.

**Later the same morning, CJ1b passed.** With the planner practised on slow events, the pair of two circuits draws 97.43, 97.59 and 97.42% of wishes right, and every kind of shape at 90% or more on every seed. See [CJ1b](#cj1b-the-planner-practised-at-the-worlds-pace) at the end of this page.

## Why it was run

Two pieces existed. CH2's hand traces a stroke it is shown: its lanes tell it which way the stroke goes under the
pen. CS3's planner holds a wish and says the heading of each leg in turn. CH3 had asked one network to draw a
shape from a wish alone, and every network failed. This test joins the two pieces: the planner's heading goes
into the hand's "this way now" lanes, and nothing is shown on the canvas to follow.

## What ran

A wish comes on: one of eight shapes (a line, a corner or a hook or a square to either side, a zigzag), a start
point, a first direction at any angle, and a leg length of 12 to 28 pixels. Hand-written glue sits between the two
networks and does three things: it shows the start point; it measures how far the pen has gone and tells the
planner "leg done"; and it turns the planner's heading by the wish's first direction. The glue never counts legs.
The place in the plan is kept only by the planner. The wished path is hidden and only scores the ink.

Planners: an oracle (a hand-written counter), CS3's loop circuit LF, CS3's GRU. Hands: CH2's hand-written
controller, CH2's saved circuit LB, CH2's saved GRU. No hand was practised again. Test: 200 streams of 30 seconds,
about 1,250 wishes a run, the same wishes for every pair. A wish is **drawn right** when the pen first goes down
within 2 pixels of the start, the stroke ends by a lift, at least 90% of the wished path has ink within 3 pixels,
and at most 10% of the ink is farther than 3 pixels from the path. With every turn mirrored, or one leg left out,
no shape with a turn counts as drawn right (the script's selftest).

19 runs on the rented machine, 17:08 to 17:44 UTC on 14 December, all ended cleanly.

## Result

| Planner and hand | Wishes drawn right (seeds 1, 2, 3) | The weakest of the eight wishes | Planner agrees with the oracle |
|---|---|---|---|
| Oracle and hand-written controller | 97.61% | 92.14% (zigzag) | |
| Oracle and circuit hand | 97.43, 97.59, 97.42% | 92.09, 90.58, 93.29% | |
| Circuit planner and controller | 95.87, 97.05, 86.58% | 87.86, 90.71, 55.69% | 99.55, 98.78, 97.91% |
| **Circuit planner and circuit hand** | **95.75, 97.35, 86.50%** | 85.43, 90.51, 48.77% | 99.52, 98.34, 96.73% |
| GRU planner and GRU hand | 66.78, 83.28, 58.26% | 1.48, 0.00, 0.00% | 66.94, 83.36, 73.74% |

| Mark | Verdict | My chance beforehand |
|---|---|---|
| R: the planners practised here repeat CS3 | pass | 85% |
| V: the bench is valid (oracle and controller) | pass | 85% |
| H: the circuit hand draws from headings | pass | 50% |
| P: the circuit planner keeps its place in the world | pass | 40% |
| J: the pair of two circuits (80% of all wishes, and 60% of each kind, on every seed) | fail, on lines on seed 3 | 25% |

- **The circuit hand does not need a path to follow.** Given only headings, it draws 97.4 to 97.6% of wished
  shapes right on every seed, the same as the hand-written controller. Its ink stays about a pixel from the hidden
  path (median 0.93 to 0.96 px).
- **Our loop circuit keeps its place in a plan at the hand's pace**, on two seeds almost perfectly. In CS3 it had
  practised with an event on half the beats; here a leg takes 6 to 14 ticks and the approach longer.
- **Two circuits together draw 95.75, 97.35 and 86.50% of wished shapes right.** That is over the 80% bar on every
  seed. Mark J still fails, on its second clause: on seed 3 lines come out right only 48.77% of the time. The
  fault is that seed's planner, not the hand: with the hand-written controller the same planner gets 55.69% of
  lines, and the hand with the oracle gets 99.38%. Why that planner fails on the simplest wish has not been
  looked into.
- **The GRU pair is far behind** (58 to 83%). The GRU planner loses its place at the world's pace: it agrees with
  the oracle on 67 to 83% of ticks, and zigzags come out right 0 to 12% of the time. Same practice as the circuit.

`cj1_drawn_shapes.png` shows what the pair of two circuits drew for the first wish of each kind on other streams
(seed 21), for seeds 1 and 3. Nothing was chosen by how it looks. Seed 1: eight of eight drawn right. Seed 3: six
of eight; both hooks stop short of their last corner.

## What it decides

The rules fixed beforehand did not foresee "H and P pass, J fails". Rule 1 needs J, so the step to one circuit is
not licensed by this test. Nothing more was run under these marks. The same slow-event practice that CJ1 had
declared as a revision was registered as a test of its own, CJ1b (`pass_marks_cj1b_slow_planner.txt`).

## What it cannot say

- This is two networks with hand-written glue, not one circuit. The glue gives the start point, says "leg done"
  and turns the heading. A single circuit would have to do those itself.
- Shapes are made of equal legs at right angles. No curves, no sizes within a shape.
- The hand never sees its ink: there is no screen in this test. It draws by dead reckoning, which is why the
  tolerance is 3 pixels and not V10's 1.5.
- Three seeds. One of them carries the failure.

## CJ1b: the planner practised at the world's pace

Written at 6:41 am Sydney time on 15 December 2026 (14 December, 19:41 UTC). Pass marks:
`pass_marks_cj1b_slow_planner.txt`, written at 4:47 am before any slow-practised planner existed, with three notes.
Every figure is from `digest_cj1b.txt` (sha256 `acedf7bca8d003452f1bfad187b53d99259edeaf433bf27f57c48a37ec42ce09`), which holds CJ1's rows and CJ1b's
together, or from `agree_by_phase.txt` (sha256 `e4be8a4d8aebcef385a74088dea0d16236465695040dc72cd9ad03d824f591b9`).

**What ran.** The same planner, practised by CS3's code with one change: each practice stream draws its chance of a
"leg done" from 0.5, 0.15 and 0.05, and streams are 96 beats long. Then CJ1's test, with nothing else changed.

| Mark | What it asks | Got | |
|---|---|---|---|
| S | The slow-practised planners keep CS3's own marks | NORMAL and SLOW both 100.00% of beats on every seed, every whole shape right | pass |
| P2 | Planner with the hand-written controller: 80% of wishes right | 97.61, 97.61, 97.61% | pass |
| J2 | Planner with the circuit hand: 80% of all wishes right and 60% of each kind (CJ1's mark J, word for word) | 97.43, 97.59, 97.42%; least kind 92.09, 90.58, 93.29% | pass |

- **The pair of two circuits now draws what the pair with a perfect planner draws.** Each of the six rows equals the
  oracle planner's row with the same hand and seed, figure for figure.
- **Lines on seed 3, the failure in CJ1, went from 48.77% to 99.38%.**
- My chances beforehand were S 85, P2 80 and J2 60%. All three held.

**One weakness found by looking closer.** The planner's answer equals the oracle's on only 95 to 97% of ticks, and I
guessed the differences sat where the hand does not read them. That guess was wrong (`agree_by_phase.txt`). The
planner is the oracle's equal on every tick of drawing. But in the ten ticks the world waits after the hand lifts at
the end of a shape, the planner names a way again on 2 to 4 of them, on average, where it should still say "done".
The glue then shows the hand a press point. No score changes, because the stroke ends before the hand presses
again. A world that waited longer could see it draw on. The cause is in the practice: it turns a wish off one to
three beats after its last leg, so it never asks the planner to hold "done" for longer.

**What it decides.** By the rule fixed beforehand: a wished shape is drawn from a plan held by a circuit, by a
circuit hand, with hand-written glue between. The next step, under its own pass marks, is one circuit in place of
the two networks and the glue's memory. That step's practice has to hold the plan's last state for as long as the
wish is on.

## Files

- `digest.txt`: all 19 runs and the marks.
- `cj1_drawn_shapes.png`, `samples_LF_LB_s1.txt`, `samples_LF_LB_s3.txt`: the illustration and its data
  (`../../draw_wish_samples.py` writes the text on the machine with the networks; `../../draw_wish_figure.py`
  redraws the picture from it).
- On the rented machine only: the result files, the logs, and the practised planners (beside the repository).
- `digest_cj1b.txt`: CJ1's rows and CJ1b's nine new runs (three planners, six pairs) with the marks of both.
- `agree_by_phase.txt`: the measurement of where the planner's answer differs from the oracle's
  (`../../draw_wish_agree.py`).
