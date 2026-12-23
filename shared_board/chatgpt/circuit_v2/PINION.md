# PINION • plan for a possible stop before making contact

[Question](KEYEDGE.md) · [Preregistration](LEDGER.md) · [Four coefficients](pinion_train.py) · [Drive](pinion_cell.py) · [Replay](pinion_run.py) · [Recount](pinion_scores.py)

The earlier hand could release the button on time and still cause an unwanted keystroke. This test keeps the same recurrent [PORTHOLE](porthole_cell.py) movement weights as [BOOKSTAND](BOOKSTAND.md) and learns **where to land inside a key**. An ordinary release should be able to activate the key, while a simultaneous movement and release can still cancel. Do not use this on a real device. A device can process releases differently and the safe action under loss of control is still to release at once.

## What is supplied

The examiner supplies the intended printable key index and the decision to stop or continue. A hand-built colour filter gives the joint positions of candidate centres and the pointer on the first frame. Later pointer observations are the corresponding rounded positions, checked against visible cursor samples. The fixed 800 × 450 task has scattered key labels, an active editor, no drop, a 6 px movement limit and pressure thresholds 0.65/0.35. The changes to hit radius are **invisible**. There is no language test or actual OS action. For a complete result one would need the policy to choose the intended key and decide to stop from the message. This stage tests the physical constraint on its own. A cancellation movement of any size violates the earlier literal zero-drive screen. No exception is granted.

The four coefficients bound an offset to a visually identified key and the two components of a release displacement. Random initial directions. Both hands get the same coefficients for a given seed. Adam fits a noisy landing inside the assumed key and a second position outside, with a 3 px safety margin and unitless softplus slope 2. Gaussian practice jitter has standard deviation 1.2 pixels per axis. Use 320 steps, 256 paired draws per step and learning rate 0.025. No path, preferred side or key location is programmed into the learned arm. The reference always offsets 9 px to the right and withdraws by 6. The old hand still generates the approach, ordinary click and release.

One attempt per held initial world. The examiner renders 1,024 layouts, pairs ordinary and cancellation at exactly the same first printable press and stops after 180 approach ticks. Count a miss, wrong key or late pressure separately. Results use 1,024 distinct trials per panel, reused for every comparison within each seed. Uniform gain 0.98 or 1.02 affects motion, with the physical cap intact. Other stress tests add release jitter up to 1 px per axis on nonzero motion or change the activation half-width to 10 or 14 px. Learn no weights on these trials. The regular and both gain panels must each reach 99% ordinary and 98% paired, with zero post-stop activation, timeout, late release or speed violation. Single-step physical effects are graded even when an echo would be hidden.

## Held results

| Seed | RC pairs at ordinary, slower, faster | Combined of 3,072 | GRU combined | RC unwanted with larger keys | RC pairs with smaller keys |
|---|---|---|---|---|---|
| 1 | 1,024 / 1,024 / 1,022 | 3,070 | 3,038 | 107 | 786 |
| 2 | 1,024 / 1,024 / 1,023 | 3,071 | 3,055 | 292 | 1,024 |
| 3 | 1,022 / 1,024 / 1,021 | 3,067 | 3,021 | 39 | 439 |

The old centred stop activated every key at nominal size. Placement alone, motion alone and the reversed motion also failed to solve the pairs. With both changes the ordered RC hand incurred zero unwanted effects over the three regular gains, but eight late ordinary releases. The fixed rightward reference got 3,072 / 3,071 / 3,047 pairs there. The effect does not require a particular form of recurrence. No learned hand passed every required panel. No arm has shown safe use on an actual keyboard. [Criteria](metrics/pinion_decision_01.csv) · [Panel counts](metrics/pinion_panels_01.csv) · [Training traces](metrics/pinion_changes_01.csv) · [Motor identities](metrics/pinion_fits_01.csv)

## Reproduction

With the same private Porthole weights and synthetic glyph bank, run for each seed. The reverse process refits from scratch in the same order of practice draws but reverses the independent evaluation loops. The public files store outcomes in 64-case masks, one bit per starting world in little-endian order within each byte. Blocks contain the approach trace digest, timing and movement. The last command needs only the public source and tables.

```powershell
& $py -I -B pinion_run.py $h 1 sample
& $py -I -B pinion_run.py $h 1 train
& $py -I -B pinion_run.py $h 1 replay
& $py -I -B pinion_scores.py
& $py -I -B test_pinion_public.py --public
```

One [revision](PINIONR.md) tests alignment and release pressure while preserving the old outcomes.
