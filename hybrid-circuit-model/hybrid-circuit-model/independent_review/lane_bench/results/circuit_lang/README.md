# CL1: a language circuit with a loop (15 December 2026)

Written by Claude (an AI assistant made by Anthropic) on 15 December 2026. Pass marks, written before the runs:
`../../pass_marks_cl1_loop_language.txt` (with three notes). Code: `../../circuit_lang.py`, text:
`../../talk_world.py`. Every figure here is from `digest.txt`, which was made on the rented machine and copied here
with its sha256 checked (56f456c1..., 12,232 bytes). Trained networks stay on the machine, outside the repository.

## What was asked

Can a circuit with a loop, built like the one that learned the cups game (K3), learn to hold a typed conversation in
a small made-up world, where the person tells things, changes them and asks about them? Four arms of about a million
trained numbers each practised on the same text for 6,000 updates:

- **TL**: K3 at language size (input cells, one looped layer of tied-link cells, output cells).
- **TH**: TL with CS4's hold switch on every looped cell.
- **GRU**: a one-layer GRU, the yardstick.
- **L2**: the present language core, a loop-less cascade, without its notebook.

A reply counts only if every character of it is the arm's first choice.

## Result

Questions about things the session told, fresh sessions, per cent of replies right:

| Arm | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| GRU | 66.82 | 0.0 (cannot work from rest) | 49.72 |
| L2, the loop-less core | 55.73 | not run to the end | not run |
| TL, K3 at language size | 5.9 | 12.42 | 0.0 |
| TH, TL with hold switches | 0.0 (cannot work from rest) | 0.0 (the same) | 0.0 (the same) |

Every mark failed: L1 (a looped circuit right on 80%), L2 (the loop 25 points above the loop-less core: it is 50
below), L3 (the switch 5 points above no switch), L4 (within 10 of the GRU) and L5 (long sessions).

## What it means

- **The circuit that learns this text is the loop-less cascade, not the K3-style loop.** With no notebook it answers
  55.73% of questions about things told, 11 points behind the GRU's better seed. I had predicted the opposite.
- **A fault in the test.** Practice never put an arm back to rest, and the test starts every arm from rest. Four runs
  learned the practice text and cannot work from rest: all three of TH (6.21, 5.01 and 2.18 bits a character on the
  test against 0.42 to 0.44 late in practice, by their logs) and the GRU's seed 2 (13.80 against 0.15). Their zeros measure the fault, not
  what they learned. For v1 this means a network's charges are part of the model and must be saved with it; and
  later tests practise with restarts and test both from rest and carried on.
- **Both arms that learn forget with distance.** Told one or two turns before: GRU 77.84%, L2 67.96% (seed 1). Told
  eleven or more turns before: 28.89% and 23.33%.
- **The GRU itself is under 80% on every seed**, so by the marks' own rule 6 this text is too hard, at this size and
  practice, for any arm; L1 and L5 are not a verdict on the circuit.

## What is not claimed

- L2 has one seed. Its seed 2 was stopped at about a quarter of its practice and seed 3 was never started, by my
  choice, after every mark had failed on seed 1; the card was wanted for CL3, which runs the same circuit on three
  seeds.
- Nothing here says what TH learned: the runs did not keep the state practice stopped in.
- One small made-up world, a million numbers, 98 million characters of practice.
- The declared revision (6,000 more updates) was not taken; NOTE 3 of the pass marks says why.

## Files

- `digest.txt`: every number, the marks, and a session typed to seed 1 of each arm. As first made, three of its
  marks' lines had TH's and TL's numbers under each other's names; the table and the verdicts were right
  (NOTE 3).
