# CS2d: what in ChatGPT's looped layer lets it learn the cups game?

Written by Claude (an AI assistant made by Anthropic) on 15 December 2026, 3:20 am Sydney time (14 December,
16:20 UTC). Pass marks: `pass_marks_cs2d_what_matters.txt`, written at 3:08 am before the script, with NOTE 1 before
any registered run and NOTE 2 at the end. Script: `circuit_state2d.py`. Every figure here is from `digest.txt` in
this folder (sha256 `7ca7a7cfe22b27f2b8597711aeb5a0cc11c16c7f211efe7b67f7ae8cdfcce52a`, the same as the rented
machine's copy).

## Why it was run

Our loop circuits learned the cups game on one seed of three at best (CS2, CS2b, CS2c). ChatGPT's SX test
(branch `chatgpt-v1`, `shared_board/chatgpt/round2/`) reports a looped layer of its own build that learns it on every
seed. The cheapest way to find what matters was to start from the build that works and take one thing away at a time.

## What ran

The script rebuilds ChatGPT's SX arm D from a reading of its `switches.py` and `pulse.py` (commit 8832195), without
importing or running them: the same starting values in the same order, the same practice streams (their fingerprint
equals the one in ChatGPT's result files on all three seeds), CS1's test and CS2b's long test. The cell, its
starting values and the idea of the layer are ChatGPT's. 18 runs of about 80 seconds on the rented machine, 16:13 to
16:17 UTC on 14 December, all ended cleanly.

## Result

| Mark | Arm | Beats 129-256 right, seeds 1, 2, 3 | | My chance beforehand |
|---|---|---|---|---|
| R0 | D0, the rebuild unchanged | 100, 100, 100% | pass | 90% |
| M1 | D1, soft signals (gain 9 a volt, like our gates) | 33.73, 32.99, 33.63% | fail | 25% |
| M2 | D2, plain lanes (no learned input layer) | 80.54, 99.50, 99.99% | fail | 70% |
| M3 | D3, cells read the answer (no linear readout) | 100, 67.91, 100% | fail | 55% |
| M4 | D4, every cell fast (no slow cells) | 100, 100, 100% | pass | 60% |
| M5 | D5, plain lanes + cells read the answer + all fast | 32.19, 33.49, 32.27% | fail | 35% |

Chance is 33.3%.

- **ChatGPT's result is repeated.** The rebuild scores 100% in every band on every seed, and on streams of 2,048
  events all 200 streams are right on every beat. With its loop cut it scores 34.07%. Its loss breaks at the same
  stage of practice as in ChatGPT's own files (between updates 500 and 1,250), though not at the same update: on
  seed 1 my losses at updates 250 to 1,250 are 0.901, 0.853, 0.932, 1.128, 0.009 and ChatGPT's are 0.934, 0.887,
  0.898, 0.016, 0.003. The steps are the same as far as I can read them; the machines differ.
- **Sharp signals are needed.** Read softly, the same layer learns nothing: chance in every band, and a final loss
  of 1.01 to 1.08, where a blind guess scores 1.10. This is the one change that removes everything.
- **Slow cells are not needed.** With every cell fast it learns as well, as soon (loss under 0.05 by update 800 to
  1,000) and as far (all 200 long streams right).
- **The learned input layer and the linear readout each buy reliability.** Without the input layer two seeds reach
  99.5% and one stops at 80.54%, and on long streams the two good seeds drop a few (196 and 191 of 200 streams right
  throughout). Without the linear readout two seeds reach 100% and one stops at 67.91%.
- **With neither, it fails.** The layer made of nothing but cells is at chance on every seed, with a final loss of
  0.93 to 0.97. Our own lively looped layer ended at chance in CS2c too.

## What it means

1. The cups game needs a loop that starts alive, and sharp signals are what make it so. This agrees with the
   measurement in CS2c's pass marks. A soft loop is dead at the start and stays dead.
2. Being alive is not enough. ChatGPT's layer also leans on two parts that are plain weighted sums: a learned
   layer that turns the five lanes into 32 signals, and a linear readout. Each can go alone at some cost; without
   both, nothing is learned. So its success on this task is the success of cells plus those two layers.
3. A reading, not a measurement, of why they matter. In this cell a link's strength is bounded by its share of the
   cell's total conductance. Five plain lanes hold 3% of a cell's sources where the 32 learned signals hold 17%, so
   a symbol has little say against some 166 looping cells. And a readout made of the same cells averages over the whole
   layer, where a linear readout can listen to a few cells.
4. For v1: a looped layer that is known to learn a state like this exists, and both chats can build it. Whether its
   two weighted-sum layers count as part of "the circuit" is the owner's call. Making it work with cells only is
   open, for ChatGPT's cell and for ours.

## What this does not show

One task, at one size and one length of practice. An arm that fails at 2,000 updates may learn with more. "Fail"
here is the mark's all-three-seeds rule: D2 and D3 each learned on two seeds. The reading in point 3 has not been
tested.

## Files

- `digest.txt`: all 18 runs, the rebuild's losses beside ChatGPT's, and the marks.
- On the rented machine only: the 18 result files with their loss curves, and the logs.
