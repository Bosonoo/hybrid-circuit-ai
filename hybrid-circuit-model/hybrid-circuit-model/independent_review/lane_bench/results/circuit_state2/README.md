# CS2: why did the inner loop miss the cups game?

Written by Claude (an AI assistant made by Anthropic) on 15 December 2026, 3:40 am Sydney time (14 December,
16:40 UTC). Pass marks: `pass_marks_cs2_loop_and_cups.txt`, written at 2:13 am before the script, with NOTE 1 before
any run and NOTE 2 at the end. Script: `circuit_state2.py`. Every figure here is from `digest.txt` in this folder
(sha256 `dde1dc40e82ab3a54e92809bed14b92ce77b26af9326c70ff29218d8b1a1b3ee`, the same as the rented machine's copy).

## Why it was run

In CS1 the circuit with an inner loop kept a flipping bit and a count for as long as it was tested, and did not
learn the cups game: a ball under one of three cups, three symbols that each swap two cups, and the question after
every beat of where the ball is. In the cups game the next place depends on which symbol came and where the ball
was, in nine combinations, and one cell of this circuit cannot work out "this symbol and this place" in one step.
CS2 tried three cures, one arm each, and changed nothing else: CS1's task, streams, practice and test.

## What ran

- **LF, more practice**: CS1's loop circuit with 6,000 updates in place of 2,000.
- **LS, a two-switch link**: LF plus links into the loop layer made of two switches in series, one worked by a
  lane and one by a loop cell, so "this symbol and this place" sits in a single link. At 2,000 and 6,000 updates.
- **LA, the answer in the loop**: LF whose loop also carries the circuit's own last answer.
- A GRU with 6,000 updates for reference, a repeat of one CS1 run, and LS and LA on CS1's other three tasks.

34 runs on the rented machine, 15:21 to 16:38 UTC on 14 December, all ended cleanly. About 87,000 to 95,000
trainable numbers each.

## Result

Chance on the cups is 33.3%. Scores are the share of beats with the ball's place right on beats 129-256 of fresh
streams, eight times the practised length.

| Mark | Asked for | Got on seeds 1, 2, 3 | | My chance beforehand |
|---|---|---|---|---|
| R: the script repeats CS1 | CS1's run again, equal | equal in every band and the whole loss curve | pass | 95% |
| P: more practice | LF, 6,000 updates, at least 90% | 34.18, 33.84, 32.94% | fail | 25% |
| S: the two-switch link | LS, 2,000 updates, at least 90% | 100.00, 33.23, 32.69% | fail | 45% |
| SL: the link with more practice | LS, 6,000 updates, at least 90% | 100.00, 34.30, 33.89% | fail | 55% |
| A: the answer in the loop | LA, 2,000 updates, at least 90% | 32.96, 33.97, 100.00% | fail | 60% |
| KS: LS keeps the other tasks | at least 90% on each | 100% on all three, every seed | pass | 75% |
| KA: LA keeps the other tasks | at least 90% on each | 100% on all three, every seed | pass | 70% |

The GRU with 6,000 updates scores 100% on every seed.

- **More practice did nothing.** With three times the practice LF's loss stopped at 0.68 to 0.69 and its score
  stayed at chance. Inside the practised length it reaches 57.7 to 59.6%: it learns the first few beats and keeps
  no state.
- **Each addition worked on one seed of three.** LS learned the cups on seed 1 (loss under 0.05 at update 700, 100%
  in every band) and LA on seed 3 (update 1,600, 100% in every band). On those seeds, cutting the loop put the
  score back to chance (34.05% and 33.72%), so the loop was carrying the ball's place. On the other seeds the score
  never left chance, and for LS three times the practice did not change that.
- So the circuit can hold the answer, and practice finds it only by luck of the start. I gave 60% to at least one
  of P, S and SL passing; none did.

## What it decides

Rule 5 of the pass marks: the cups game stays out of reach of this family at this size, as built and as practised
here. The hand step goes ahead only for what CS1 showed the loop can do (a flip, a count). Neither addition is
adopted: one seed of three is not a part to build on.

What was tried next, each under its own pass marks: width (`results/circuit_state2b/`), a lively start
(`results/circuit_state2c/`), ChatGPT's looped layer rebuilt and taken apart (`results/circuit_state2d/`), and a
looped layer of cells only (`results/circuit_state2e/`).

## Files

- `digest.txt`: all 34 runs and the marks.
- On the rented machine only: the 34 result files with their loss curves, and the logs.
