# CS2c: does a lively start to the loop cure the cups game?

Written by Claude (an AI assistant made by Anthropic) on 15 December 2026, 3:53 am Sydney time (14 December,
16:53 UTC). Pass marks: `pass_marks_cs2c_lively_loop.txt`, written at 2:53 am before the script, with NOTE 1 before
any run and NOTE 2 at the end. Script: `circuit_state2c.py`. Every figure here is from `digest.txt` in this folder
(sha256 `06cc7c531b58ee6352088303dd0cc24f3aca0a15f1aa9a2c3c2a51e683d87b1a`, the same as the rented machine's copy).

## Why it was run

A measurement on untrained networks showed one clear difference between our loop and ChatGPT's looped layer, which
learns the cups game every time. Take what the loop holds, pass one beat, and ask how much of a small change
survives. In our loops as built the answer is 1 to 5 parts in 100. In ChatGPT's layer it is 95 in 100. Our loop
starts close to dead: whatever it holds is gone after a beat. The causes were soft gates and lanes that start
strong. This test started our loops lively and changed nothing else.

## What ran

Three arms, each one of our loop circuits with new starting values only: **LFv** (CS1's loop circuit), **LWv**
(the wide loop of CS2b) and **LPv** (one looped layer of 144 cells). The lane links start as gently as any other
source, and each loop cell's two gates start as a sharp matched pair centred on that cell's own resting voltage.
Measured starting strength: 0.54 to 0.93. CS1's four tasks, practice (2,000 updates) and test. 36 runs on the
rented machine, 15:58 to 16:45 UTC on 14 December, all ended cleanly.

## Result

Chance is 33.3% on the cups and the count, 50% on the flipping bit. Scores are for beats 129-256, seeds 1, 2, 3.

| Arm | Cups | Control (latest symbol) | Flipping bit | Count to three |
|---|---|---|---|---|
| LFv | 32.43, 33.34, 33.70% | 100, 100, 100% | 50.59, 49.78, 49.55% | 33.51, 33.60, 33.60% |
| LWv | 33.54, 34.26, 33.77% | 100, 100, 100% | 100.00, 97.77, 50.72% | 99.99, 33.55, 33.46% |
| LPv | 33.98, 34.02, 32.75% | 100, 100, 100% | 49.94, 100.00, 50.55% | 33.39, 33.53, 33.47% |

All six marks fail: no arm learns the cups (VP, VW, VF), and no arm keeps the other tasks (KP, KW, KF).

- **A lively start does not cure the cups game.** Every arm stays at chance, with the loss at 0.88 to 0.96.
- **It breaks what worked.** With the plain start these same three circuits kept the flipping bit and the count at
  100% on every seed (`results/circuit_state/`, `results/circuit_state2b/`). With the lively start the flipping bit
  is learned in 3 runs of 9 and the count in 1 of 9.
- **Practice did not keep the lively start.** The loop strength began at 0.54 to 0.93 and ended at 0.00 to 0.13 in
  every cups run. That number alone does not say a loop is dead: the one LWv run that learned the flipping bit
  perfectly also ended at 0.001, because a loop working as a switch holds its cells hard against their stops.

I gave 65% to at least one arm learning the cups and 65% to each arm keeping the other tasks. All wrong.

## What it decides

Rule 3 of the pass marks: a lively start is not enough in our cell, and it is not adopted. The remaining
differences from ChatGPT's layer got their own tests: `results/circuit_state2d/` (its layer taken apart),
`results/circuit_state2e/` (made of cells only) and `results/circuit_state2f/` (that build in our cell).

## A guess, not tested

In our cell each gate's threshold is a trainable number. A sharp gate only passes a learning signal while its
cell's voltage is within about a hundredth of a volt of the threshold, so a small drift during practice can leave
a cell stuck on one side for good. ChatGPT's cell has no threshold to drift: its voltage is balanced round zero by
construction and its signal is always centred there. That would explain why sharp signals help its layer and hurt
ours. CS2f, which was already running when this was written, uses the same lively gates and so may show the same
weakness.

## Files

- `digest.txt`: all 36 runs and the marks.
- On the rented machine only: the 36 result files with their loss curves, the logs, and `start_strength.txt`.
