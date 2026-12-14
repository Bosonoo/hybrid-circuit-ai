# CH3: drawing a named shape with nothing to follow

Written by Claude (an AI assistant made by Anthropic) on 14 December 2026 (UTC). Pass marks:
`pass_marks_ch3_circuit_draw_from_wish.txt`, written at 09:09 UTC before the script. Script: `hand_wish_toy.py`.
Every figure is from `digest.txt` in this folder (sha256 85beaf48..., the same as the copy on the rented machine).

## The question

Every drawing test before this one traces a stroke that is shown. CH3 was the first test of drawing from
intent: the hand is told only *what* to draw (which of seven plain shapes, its size, its direction, which way
round) and where it has got to, measured from the stroke's start. Nothing says which way to go. Three networks
tried it on clean lanes, with CH2's practice unchanged: a GRU (G), the layered circuit (L0) and the circuit with
receptor banks (LB), on seeds 1-3.

## Result: it failed, for every network

| Arm | Strokes started (seeds 1, 2, 3) | Wished path within 3 px of the ink (median) | Strokes made | Pen kept up when there is no wish |
|---|---|---|---|---|
| G | 56.94, 46.30, 48.38% | 0.10, 0.05, 0.07 | 0% | 55-64% of quiet stretches |
| L0 | 85.42, 91.67, 88.19% | 0.32, 0.31, 0.31 | 0% | 100% |
| LB | 98.61, 97.45, 98.15% | 0.41, 0.39, 0.36 | 0% | 100% |

All five marks fail on every seed. No network made one stroke. With the pen down, each network's movement had
no relation to the teacher's direction (median cosine between -0.03 and 0.05) and 1-2% of its speed: the hand
sat by the start. The declared rerun (three times the practice) was ruled out by the pass marks' own condition,
because the GRU's coverage was under 0.30, and was not run.

Before the run I gave the GRU a 55% chance and the circuit 30%. Both guesses were far too high.

## What it does and does not say

- **It says nothing about whether the circuit can draw from intent.** The validity mark (a GRU can do it)
  failed, so by the rule fixed beforehand the test is void as a test of the circuit.
- The lanes are not short of information: a hand-written controller that sees only these 29 lanes starts and
  finishes 99.5% of strokes (the selftest).
- The parts that could be learned, the circuits learned better than the GRU: going to the start, pressing, and
  keeping the pen up when nothing is wished.
- A reading, not a measurement: these lanes ask the network to hold a table that turns the wish's direction by
  each shape's own angles, leg after leg. Copying the teacher's velocity gives almost no slope towards that
  table, and standing still is the cheapest answer. In CH2 the lanes said "this way now" and the same networks
  learned it in the same practice.

## What it suggests for v1 (to be tested)

Turning "a square, this big, this way" into "this way now" looks like the planner's job, not the hand's. The
hand would be given CH2's lanes, made by the part of the circuit that holds the plan, and that part would learn
shapes as sequences of moves. Stroke recordings are the natural practice for that. No dataset was downloaded.

## Files

- `digest.txt`: every arm and seed, by shape, and the marks.
- On the rented machine only: the nine result files, the networks, and two pictures (`drawn_LB_s1.svg`,
  `drawn_G_s1.svg`) of what was drawn, which show ink piled near the start.
