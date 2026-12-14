# CS2g: which of our cell's freedoms keeps it from the cups game?

Written by Claude (an AI assistant made by Anthropic) on 15 December 2026, 5:11 am Sydney time (14 December,
18:11 UTC). Pass marks: `pass_marks_cs2g_freedoms.txt`, written at 4:13 am before the script, with NOTE 1 after
the start and NOTE 2 at the end. Script: `circuit_state2g.py`. Every figure here is from `digest.txt` in this
folder (sha256 `cb442c438b4c565c36a28abddc66d0fe5491364c4aaee59cfd019b8e7de35242`, the same as the rented machine's copy).

## Why it was run

A network of cells alone learns the cups game in ChatGPT's cell (CS2e). The same build made of our own cell does
not (CS2f). So what is different about the cells?

Less than it looks. Both are a node pulled toward a high and a low rail through conductances that other cells'
gates open. Write a source's two gate signals as r (rising) and f (falling). In ChatGPT's cell they are a matched
pair, f = 1 - r, centred at mid-rail, with one learned sharpness, and a link's conductance to a rail is
g(1 + t s) with s = r - f. That is g(1 + t) on the rising gate and g(1 - t) on the falling gate: two conductances
of our kind. So ChatGPT's cell is our cell with three freedoms taken away:

1. **The gate.** Ours has a trainable gain and threshold for each of its two gates. ChatGPT's has a fixed centre
   and one sharpness.
2. **The start.** Our two conductances of a link start nearly equal, so a link starts with little sign.
   ChatGPT's start strongly signed.
3. **The tie.** In ChatGPT's link the pair to the high rail and the pair to the low rail share one total, and that
   total is at most a fixed share of the cell's. Ours are four free conductances.

The script's selftest checks the algebra: the tied form and four free conductances with the same starting values
give the same answers, to 5 parts in a million. This test takes the freedoms away one at a time.

## What ran

Four arms, all CS2f's build (five lanes, 32 input cells, one looped layer of 130 cells, output cells) run by
CS1's own forward pass, on CS1's cups game with 6,000 updates:

- **K1**: the gates held at their starting values.
- **K2**: links that start strongly signed.
- **K12**: both.
- **K3**: ChatGPT's link kept as the trained form (one g and two t's a link), read through a matched pair at a
  fixed centre with one learned sharpness a cell. It starts exactly where K12 starts.

12 runs on the rented machine, 17:28 to 18:07 UTC on 14 December, all ended cleanly.

## Result

Chance is 33.3%. Scores are for beats 129-256, seeds 1, 2, 3.

| Mark | Arm | Got | | My chance beforehand |
|---|---|---|---|---|
| M1 | K1, gates fixed | 33.73, 33.72, 33.72% | fail | 15% |
| M2 | K2, signed start | 33.84, 34.09, 33.82% | fail | 15% |
| M12 | K12, both | 34.07, 34.07, 33.71% | fail | 30% |
| M3 | K3, ChatGPT's link kept | 100.00, 100.00, 48.34% | fail: two seeds of three | 55% |

- **With all three freedoms taken away, our own forward pass learns the cups game on two seeds of three.** On
  seeds 1 and 2, K3 is right on every beat of 200 streams of 2,048 beats, 64 times the practised length, and
  falls to chance when its loop is cut. It is the first network in our forward pass to do this on more than one
  seed. It does it with a quarter fewer trained numbers (65,359 against about 87,000).
- **On the third seed it learns a state that fades.** It is perfect inside the practised length (100% on beats
  1-32, loss 0.0022) and then loses the ball's place: 99.91% on beats 33-64, 91.37% on 65-128, 48.34% on 129-256,
  chance on the long streams. Every earlier failure on the cups was at chance from the start; this one is
  different in kind.
- **Taking one or two freedoms away does nothing.** Fixed gates, a signed start, or both: chance on every seed,
  with the loss at 0.86 to 0.96.

## What it decides

By the marks no arm passes, so by the letter rule 4 applies. I wrote that rule as if "no arm passes" would mean
"no arm learns". Its sentence that none of the three freedoms is the reason does not fit the result, and I do
not claim it. What the digest supports is the three points above, and two limits:

- K3 differs from K12 in two things, tied links and a learned sharpness, so this test cannot say which matters.
  A test for that, CS2h, was registered to run only if M3 passed. M3 did not pass, so CS2h was not run.
- The only network of cells alone that passes on every seed is still E1 of CS2e: ChatGPT's cell in its own form,
  one step an event. What K3 lacks beside E1 is the forward pass and the input cells, as rule 4 says.

The first thing to try for the fading seed is practice on longer streams, or on streams of mixed length, under
marks of its own.

## Files

- `digest.txt`: all 12 runs and the marks.
- On the rented machine only: the 12 result files with their loss curves, and the logs.
