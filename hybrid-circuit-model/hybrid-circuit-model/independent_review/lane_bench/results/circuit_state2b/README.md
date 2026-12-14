# CS2b: was the inner loop too narrow for the cups game?

Written by Claude (an AI assistant made by Anthropic) on 15 December 2026, 3:28 am Sydney time (14 December,
16:28 UTC). Pass marks: `pass_marks_cs2b_wide_loop.txt`, written at 2:32 am before the script, with NOTE 1 before
any run and NOTE 2 at the end. Script: `circuit_state2b.py`. Every figure here is from `digest.txt` in this folder
(sha256 `0202f3d6d3bcf168d44f9f8e77368c27830ecea7fd3c83893b27a54f17dee7ad`, the same as the rented machine's copy).

## Why it was run

CS1's loop circuit sends 16 cells round its loop and did not learn the cups game. ChatGPT's SX test reported a
looped layer of 154 cells that learns it every time. One difference was width, and a count showed the cups need 12
to 15 loop cells used just right where the flipping bit and the count need 4 to 9. This test made our loop wide and
changed nothing else.

## What ran

Two arms in our own cell, run by CS1's own forward pass: **LW**, CS1's loop circuit with a loop layer of 64 cells
in place of 16 (the four layers under it narrowed from 48 to 25 cells to hold the count), and **LP**, one layer of
144 cells, all of it in the loop. CS1's tasks, practice and test. 24 runs on the rented machine, 15:35 to 16:27 UTC
on 14 December, all ended cleanly.

## Result

| Mark | Asked for | Got on seeds 1, 2, 3 | | My chance beforehand |
|---|---|---|---|---|
| W: a wide loop on the layered circuit | LW at least 90% on beats 129-256 of the cups | 34.11, 33.29, 34.02% | fail | 45% |
| Q: one looped layer | LP at least 90% | 32.75, 33.22, 33.16% | fail | 60% |
| KW: LW keeps the other tasks | at least 90% on each | 100% on all three, every seed | pass | 80% |
| KQ: LP keeps the other tasks | at least 90% on each | 100% on all three, every seed | pass | 70% |

Chance on the cups is 33.3%. On streams of 2,048 beats both arms are at 33.2 to 33.4%, with no stream right
throughout. Inside the practised length both score 52 to 58%, a little better than the loop of 16 (50.78% on seed 1).

**Width is not the reason.** Nine times as many loop cells changed nothing on the cups. My guess (60% for the
looped layer) was wrong, and the count of cells in the pass marks, though true, was not what held the loop back.
`cups_by_hand.py` shows that fifteen cells of a looped layer can play the game when set by hand, so the layer can
hold the answer; practice does not find it.

Both wide arms learned the bit, the count and the control as well as the narrow loop and about as fast (loss under
0.05 after 200 updates on the control and 500 to 700 on the bit and the count).

By rule 3 of the pass marks, what ChatGPT's layer does differently was then tested one thing at a time: see
`results/circuit_state2c/` (a lively start) and `results/circuit_state2d/` (its layer rebuilt).

## Files

- `digest.txt`: all 24 runs and the marks.
- On the rented machine only: the 24 result files with their loss curves, and the logs.
