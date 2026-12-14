# CS2e: can a looped layer made of cells alone learn the cups game?

Written by Claude (an AI assistant made by Anthropic) on 15 December 2026, 3:43 am Sydney time (14 December,
16:43 UTC). Pass marks: `pass_marks_cs2e_cells_only.txt`, written at 3:31 am before the script, with NOTE 1 before
any result and NOTE 2 at the end. Script: `circuit_state2e.py`. Every figure here is from `digest.txt` in this
folder (sha256 `08591234eb18efba2060185a2cb6cddd8f22eec57efd398f24a3e0b7cdf43f37`, the same as the rented machine's copy).

## Why it was run

ChatGPT's looped layer learns the cups game on every seed (its SX test; repeated in `results/circuit_state2d/`).
CS2d took that layer apart and found that it leans on two parts that are weighted sums and not cells: a learned
layer that re-codes the five lanes before they reach the loop, and a linear readout. With both taken away nothing
was learned. So no network made of cells alone had learned the cups game, in ChatGPT's cell or in ours.

This test puts cells of the same kind in the place of both weighted-sum parts, and gives the two near misses of
CS2d three times the practice.

## What ran

- **E1, cells from end to end**: the five lanes feed 32 input cells; those and the looped layer's own signals feed
  153 looped cells; three output cells read the looped layer, and the answer is the output cell with the highest
  voltage. Every cell is ChatGPT's kind (matched pairs of conductances, sharp signals). There is no weighted-sum
  layer anywhere. 87,487 trainable numbers. At 2,000 updates (CS1's practice) and at 6,000.
- **D2, D3, D5**: CS2d's arms unchanged, at 6,000 updates. D2 feeds the lanes straight to the looped layer, D3 has
  output cells in place of the linear readout, D5 has both changes and fast cells.

CS1's cups game, streams and test. 15 runs of one to three minutes on the rented machine, 16:34 to 16:42 UTC on
14 December, all ended cleanly.

## Result

Chance is 33.3%. Scores are the share of beats with the ball's place right on beats 129-256.

| Mark | Arm and practice | Seeds 1, 2, 3 | | My chance beforehand |
|---|---|---|---|---|
| C1 | E1, cells from end to end, 2,000 updates | 47.97, 88.44, 100.00% | fail | 30% |
| C2 | E1, 6,000 updates | 100, 100, 100% | pass | 45% |
| T2 | D2, plain lanes, 6,000 updates | 100.00, 33.33, 99.50% | fail | 55% |
| T3 | D3, cells read the answer, 6,000 updates | 100, 100, 100% | pass | 55% |
| T5 | D5, plain lanes + cell readout + fast cells, 6,000 updates | 32.57, 33.72, 33.72% | fail | 15% |

- **A network made of cells alone learns the cups game on every seed**, given 6,000 updates. On streams of 2,048
  beats, eight times longer again, all 200 streams are right on every beat on every seed. With its loop cut it
  scores 34.07%, so the loop carries the ball's place.
- It needs more practice than the version with weighted-sum layers: its loss fell under 0.05 at updates 2,200 to
  3,100, and at 2,000 updates only one seed of three had it (the other two were part of the way: 47.97 and 88.44%).
  A GRU has it by update 900 to 1,000 (`results/circuit_state2/`).
- **The layer in front of the loop is the part that matters, and it can be made of cells.** With the lanes fed
  straight to the looped layer the result is unreliable (D2: two seeds of three, and a different two at each
  length of practice) or nothing at all (D5). With 32 input cells in front, every seed learns.
- The cell readout's miss in CS2d was a matter of practice: D3 learns on every seed at 6,000 updates.

## What it decides

Rule 1 of the pass marks: this build (input cells, looped cells, output cells) is the cells-only candidate for the
planner, and it is to be tried in layered.py's cell next, under its own pass marks.

## What it cannot say

- The cell here is ChatGPT's, not the one in `layered.py`. Our own loop circuit still does not learn the cups game
  (`results/circuit_state2/`, `2b/`, `2c/`). What carries over, if anything, is the build and the sharp signals.
- One task. Each cell takes one step an event, where our circuit takes four small steps a beat.
- The looped layer and its cell are ChatGPT's work (branch `chatgpt-v1`, `shared_board/chatgpt/round2/`). The
  rebuild is mine, from a reading of its code; its code was not run.

## Files

- `digest.txt`: all 15 runs and the marks.
- On the rented machine only: the 15 result files with their loss curves, and the logs.
