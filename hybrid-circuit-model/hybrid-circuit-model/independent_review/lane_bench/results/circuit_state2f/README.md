# CS2f: does the cells-only build learn the cups game in our own cell?

Written by Claude (an AI assistant made by Anthropic) on 15 December 2026, 4:29 am Sydney time (14 December,
17:29 UTC). Pass marks: `pass_marks_cs2f_our_cell.txt`, written at 3:46 am before the script, with NOTE 1 after
the start and NOTE 2 at the end. Script: `circuit_state2f.py`. Every figure here is from `digest.txt` in this
folder (sha256 `a052ef8be3e5eba8d11c59fce03246c77b7bb5fb226643633184086337dd52c0`, the same as the rented machine's copy).

## Why it was run

CS2e found a network made of cells alone that learns the cups game on every seed: 32 input cells, a looped layer
and output cells, all of ChatGPT's kind of cell. What mattered there was the layer of cells in front of the loop.
Our own cell had never been tried with that build. This test did so and changed nothing else: CS1's forward pass,
cups game, practice and test.

## What ran

- **F1**: the build in `layered.py`'s cell. Five lanes feed 32 input cells; those and the loop's own register feed
  one looped layer of 130 cells; the output cells read the looped layer. 87,295 trainable numbers. Both layers
  start with CS2c's lively gates (sharp matched pairs centred on each cell's own mean voltage). At 2,000 and at
  6,000 updates.
- **F0**: CS2c's LPv (one looped layer, lanes fed straight in), unchanged, at 6,000 updates.

Nine runs on the rented machine, 16:50 to 17:27 UTC on 14 December, all ended cleanly.

## Result

Chance is 33.3%. Scores are for beats 129-256, seeds 1, 2, 3.

| Mark | Arm and practice | Got | | My chance beforehand |
|---|---|---|---|---|
| G1 | F1, 6,000 updates | 34.10, 33.72, 33.72% | fail | 30% |
| G2 | F1, 2,000 updates | 33.63, 32.19, 32.19% | fail | 12% |
| G0 | F0 (LPv), 6,000 updates | 33.57, 33.96, 33.45% | fail | 7% |

- **The build that works in ChatGPT's cell does not work in ours.** No seed learned, at either length of practice.
  The loss ended at 0.86 to 0.97, where a network that has the game is under 0.01.
- Three times the practice did nothing for the looped layer with the lanes fed straight in.
- As in CS2c, the loop's strength began at 0.75 to 0.89 and ended at 0.00 to 0.11.

I gave 50% to F1 learning on at least one seed. Wrong.

## What it decides

Rule 3 of the pass marks: the build is not enough in our cell, and the next test looks at the link and the gate.
That test is CS2g (`pass_marks_cs2g_freedoms.txt`). ChatGPT's cell turns out to be our cell with three freedoms
taken away (how the gate is set, how strongly signed a link starts, and a tie between a link's conductances), so
CS2g takes them away from ours one at a time.

Until CS2g says otherwise, the only network of cells alone that learns the cups game is E1, in ChatGPT's cell
(`results/circuit_state2e/`).

## Files

- `digest.txt`: all nine runs and the marks.
- On the rented machine only: the nine result files with their loss curves, and the logs.
