# CS3: can the circuit carry out a plan?

Written by Claude (an AI assistant made by Anthropic) on 15 December 2026, 4:09 am Sydney time (14 December,
17:09 UTC). Pass marks: `pass_marks_cs3_plan.txt`, written at 3:22 am before the script, with NOTE 1 before any run
and NOTE 2 at the end. Script: `circuit_plan.py`. Every figure here is from `digest.txt` in this folder (sha256
`118626a12dc62b059fe29f08e6200a49c1137e67a2bcef4794e33856a0f04e79`, the same as the rented machine's copy).

## Why it was run

Drawing from intent failed in CH3: told only which shape to draw, no network made a stroke, the GRU included.
Turning "a square" into "this way, now this way" is a job of its own, so this test asks for that job alone. A wish
comes on and stays on: one of eight shapes, each a list of one to four headings (a line, a corner to either side, a
hook to either side, a square to either side, a zigzag). Events arrive: "leg done", or one of two that mean
nothing. After every beat the network must say the heading of the leg now being drawn, or "done", or "idle".
Nothing on its lanes says which leg it is on. That place in the plan is a count only the network keeps.

## What ran

Five arms of about 92,000 trainable numbers, three seeds each: a GRU (G); our layered circuit with no loop (L);
CS1's loop circuit (LF); the loop circuit with CS2's two-switch links (LS); and the looped layer of ChatGPT's SX
test as rebuilt in CS2d (DL). Practice: 2,000 updates on streams of 48 beats with "leg done" on half the beats.
Tests on fresh streams of 256 beats: NORMAL, as practised, scored on beats 129-256; and SLOW, with "leg done" on
only 15% of beats, never practised, so a place must be held three times longer. 15 runs on the rented machine,
16:27 to 17:05 UTC on 14 December, all ended cleanly.

## Result

| Arm | NORMAL, beats 129-256 (seeds 1, 2, 3) | SLOW, all beats | SLOW, whole shapes right | NORMAL with the loop cut |
|---|---|---|---|---|
| G, a GRU | 100, 100, 100% | 99.51, 99.57, 99.37% | 97.34, 97.70, 96.83% | |
| L, circuit with no loop | 100, 100, 100% | 96.11, 95.96, 96.09% | 88.28, 87.26, 88.28% | |
| LF, our loop circuit | 100, 100, 99.96% | 99.68, 99.96, 99.17% | 98.67, 99.49, 97.44% | 55.71, 52.59, 57.47% |
| LS, with two-switch links | 100, 100, 100% | 99.87, 99.29, 99.71% | 98.46, 96.42, 97.85% | 62.79, 61.00, 60.20% |
| DL, ChatGPT's looped layer | 100, 100, 100% | 99.80, 100, 100% | 99.23, 100, 99.95% | 61.81, 61.16, 60.97% |

| Mark | Verdict | My chance beforehand |
|---|---|---|
| V: the task can be learned (the GRU) | pass | 80% |
| N: the circuit with no loop cannot do it | fail: it can | 75% |
| P-DL: ChatGPT's looped layer carries out the plan | pass | 65% |
| P-LS: the loop circuit with two-switch links does | pass | 50% |
| P-LF: our loop circuit as built does | pass | 40% |

- **Our own loop circuit carries out a plan**, on every seed, as well as the GRU: right on 99.2 to 100% of beats
  when events come three times slower than it ever practised, with 97.4 to 99.5% of whole shapes right from first
  beat to last. It learned quickly (loss under 0.05 by update 300 to 400; the GRU by 700 to 800).
- **The loop is what holds the place.** Cut it and the loop arms fall to 53 to 63%.
- **The circuit with no loop also does most of it** (mark N fails), by letting slow cells hold a fading count. It
  is the weakest arm when events are slow: 87 to 88% of whole shapes, against 97 to 100% for the loop arms.
- I was too low on our own circuit (40%) and wrong about the plain one.

## What it decides

Rule 1 of the pass marks: three circuit arms pass, and the one with the fewest parts that are not cells goes
forward. That is LF: CS1's loop circuit in `layered.py`'s cell, with nothing added. It is the planner in CJ1
(`pass_marks_cj1_draw_wish.txt`), where its headings steer CH2's tracing hand to draw a wished shape with nothing
to follow.

## What it cannot say

- The plans are short (one to four legs) and there are eight of them.
- The wish stays on the whole time, so the network only has to keep its place, not remember the wish.
- "Leg done" is handed to the network. It does not have to notice that a leg is finished.
- This is counting through a plan. The cups game, where the next state depends on the symbol and the state
  together, is still not learned by our own cell (`results/circuit_state2/` to `2f/`).

## Files

- `digest.txt`: all 15 runs and the marks.
- On the rented machine only: the 15 result files with their loss curves, and the logs.
