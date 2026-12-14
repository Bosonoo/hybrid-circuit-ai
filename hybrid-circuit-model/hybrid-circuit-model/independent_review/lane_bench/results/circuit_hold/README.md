# CS4: a hold switch on the loop cell

15 December 2026. Pass marks, predictions and notes: `pass_marks_cs4_hold_switch.txt`. Script: `circuit_hold.py`.
Result file: `digest.txt` (sha256 2ae595d9c7a71a38...).

## The question

Our cell always moves toward the voltage its inputs point to. It cannot do nothing. To keep a state for a beat it
has to work the state out again and write it back. On the cups game that showed as fading: on seed 3 no version
of the loop held the ball for 2,048 beats (CS2g, CS2i).

A GRU's unit can keep what it has. In a circuit that is one more switch, in series between the cell's node and all
of its links. Shut, the capacitor holds its charge. Open, the cell is the cell as before. The switch is worked by a
control node that sees what its cell sees.

## What was run

H3 is CS2g's K3 (tied links, centred gates) with that switch on every looped cell. 18 runs on processors: the cups
game on six seeds (6,000 updates), LATEST, TOGGLE and COUNT3 on three seeds (2,000 updates), and CS3's planner task
on three seeds.

## Result: every mark passes

| Mark | What it asks, on every one of seeds 1-3 | Result | |
|---|---|---|---|
| H1 | The cups: 90% or more on beats 129-256 | 100.00, 100.00, 100.00 | PASS |
| H2 | The cups, long test: 90% or more on beats 1,025-2,048 | 100.00, 100.00, 100.00 | PASS |
| H3 | The cups are learned sooner than K3: loss under 0.05 by update 2,000 | 1,200, 1,400, 1,700 (K3: 4,100, 2,800, 2,700) | PASS |
| HK | LATEST, TOGGLE, COUNT3: 90% or more on beats 129-256 | 100.00 on every task and seed | PASS |
| HP | The planner task: 90% or more, NORMAL and SLOW | NORMAL 100.00 x3; SLOW 99.81, 99.97, 99.59 | PASS |

Seeds 4-6 of the cups, not marked: 100.00 on beats 129-256 and on the long test. On all six seeds every one of the
200 long streams is right on all 2,048 beats. With the loop cut the cups networks are at chance (33.4 to 34.1%).

My chances before the run were 85, 65, 50, 85 and 80%. All five held.

## What it decides

By the rule fixed beforehand, the hold switch becomes part of the loop cell for anything that has to hold state.
The fading seed is cured in the cell, not by more practice.

## What the switches did

After practice the switches are still mostly open: a mean gate of 0.73 to 0.81 on swap beats and 0.71 to 0.79 on
empty beats, from 0.84 at the start. They are a little more shut on empty beats on every seed, as I guessed, by
0.018 on average. So the cure is not that they shut wholesale between swaps. Single cells have not been looked at.

## What it does not show

- **Size.** H3 trains 107,739 numbers on the cups; K3 trains 65,359, at the same 130 cells. This test cannot say
  whether the switch or the extra numbers did it. A K3 with as many numbers has not been run.
- **Text.** These are small symbol tasks. CL1 (`pass_marks_cl1_loop_language.txt`) asks whether the same cell reads
  and answers text.
- COUNT3, seed 1: the practice loss ended at 0.0519, though every test of it is 100.00.

## A false start

The runs were first started at 22:07:00 UTC and stopped 70 seconds later, before any result, to mend the script's
report on the switches and to make it save the trained networks (NOTE 1). They were started again at 22:13:43 UTC.
The trained networks are outside the repository, on the rented machine.
