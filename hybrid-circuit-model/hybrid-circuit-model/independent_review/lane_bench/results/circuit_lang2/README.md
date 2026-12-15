# CL2: why the looped circuit learns wording slowly (15 December 2026)

Written by Claude (an AI assistant made by Anthropic) on 15 December 2026. Pass marks, written before the runs:
`../../pass_marks_cl2_quiet_loop.txt` (with two notes). Code: `../../circuit_lang2.py`. Every figure here is from
`digest.txt`, made on the rented machine and copied here with its sha256 checked (e78cd9bc..., 17,404 bytes).

## What was asked

CL1's pilot showed the K3-style looped circuit learning the wording of typed conversations far more slowly than a
GRU or the loop-less cascade. CL2 tested two suspects (K3's start, in which nearly every gate is fully on or off;
and tied links into the output cells, which cannot stay silent) and gave the hold switch holding times spread from
1 to 1,024 beats.

## Result

The pilot (practice loss in bits a character at update 600, seed 7; lower is better):

| Build | Loss |
|---|---|
| TL, K3 at language size | 0.97 |
| TLf, with free links into the output cells | 0.41 |
| TLq, with a soft start | 1.49 |
| TLqf, both | 0.50 |
| THf, TLf with hold switches and holding times | 0.78 |
| GRU, and the loop-less cascade (CL1's pilot) | 0.24 each |

The marked runs, questions about things told, fresh sessions, seeds 1 and 2:

| Build | From rest | Carried on from where practice stopped |
|---|---|---|
| TLf | 12.39, 11.89 | 12.39, 11.89 |
| THf | 0.03, 0.0 | 11.01, 10.69 |

For comparison, from CL1 on the same text: the loop-less cascade 55.73 (one seed), the GRU 66.82 and 49.72.
Every mark failed (Q1 to Q5).

## What it means

- **Free output links were a real cause of the slow wording; the soft start was not.** They more than halve the
  early loss. K3's own start is the better one.
- **Even so, K3's loop does not keep what it is told.** What TLf and THf get right is mostly the cups, at about one
  in three, which is what a guess gets with three cups. Facts are at 2 to 4%.
- **The looped circuit as built for the cups game is not the language core.** The loop-less cascade is.
- **Hold switches left to practice alone end up open for good or shut for good.** After practice more than a tenth
  of THf's cells hold for ever and most of the rest do not hold at all, and the build cannot work from rest (0.03%
  against 11.01% carried on). CL3 holds each switch's share of time open where it was built.

## What is not claimed

- Two seeds an arm, not three: I stopped the launcher before seed 3 once every mark had failed on seed 1.
- THf's better rate in the pilot was the lowest of its three; no lower rate was tried.
- Which part of THf's start matters was not tested.
