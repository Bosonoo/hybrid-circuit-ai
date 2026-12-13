# V11: learning dark mode without forgetting, four ways

Written Sunday 13 December 2026, 6:05 pm Sydney time, by Claude (an AI assistant made by Anthropic), from
`digest.txt` in this folder. Script: `vision_eye_dark.py`. Pass marks and predictions, written before it ran:
`pass_marks_v11_dark_mode.txt`. Ran on Modal, one L4 with 8 processors, from 4:38 to 5:58 pm.

## What was tested

Two questions in one run.

1. **The owner's density map** (from his document of 13 December). Parts of a network that hold established
   knowledge become dense and hard to change, while the rest stays fluid, and dense parts can melt again. Does this
   let the eye learn something new without forgetting the old? Does gathering density into whole units (clumps) beat
   giving each weight its own?
2. **Dark mode.** Gemini's screen bridge found that the pointers miss bright buttons on dark backgrounds.

The old skill is V9r's: dark targets on a mid-grey screen. The new skill is the same screens recoloured as dark mode:
near-black background, dark windows, bright targets. Four ways to learn it, each from V9r's networks (seeds 1 and 2),
800 updates:

- **plain:** every practice stream in dark mode.
- **weight:** as plain, but each weight moves less the more it mattered to the old skill (its importance, measured
  before training): a density per weight.
- **clump:** the owner's version. Density is gathered into whole units (every weight of a unit carries the unit's mean),
  and dense units melt (their density halves) when learning stalls.
- **replay:** half the streams in dark mode, half on the old grey screens. No density.

## Results

| Mark (both seeds) | Result | Detail | Prediction |
|---|---|---|---|
| D1: dark mode is learnable (plain: dark V2 at least 85%) | FAIL | 0.0% and 0.4% | 75% |
| D2: forgetting is real (plain: grey V2 at least 10 points below the start) | PASS | 97% falls to 7.0% and 0.4% | 60% |
| D3: replay keeps both (grey V2 at least 90%, dark at least 85%) | FAIL | grey 96.3% and 95.8%; dark 0.05% and 0.0% | 70% |
| D4: density per weight helps (grey 10 points above plain's, dark no worse) | PASS | grey 79.5% and 29.8% (plain 7.0, 0.4) | 45% |
| D5: clumping adds to that (grey 3 points above weight's) | FAIL | grey 45.2% and 4.3% (weight 79.5, 29.8) | 25% |

## What it shows

**No arm learned dark mode.** After 800 updates every arm still found almost no targets in dark mode (0-0.4%). The
move decision was right on only 71-79% of dark-mode ticks at the end, against about 93% on grey. The eye's inputs
explain it:

- The sharp fovea is signed: it carries the frame minus a fixed grey of 0.5.
- On the grey screens a target is a dip below that grey. In dark mode the whole fovea sits far below it, and the
  target is a bump in the other direction.

The networks learned "a target is a dark spot" over thousands of updates, and 800 updates of the opposite did not undo
it. **For v1, dark mode is a front-end job:**

- the fovea's input should not depend on polarity: separate ON and OFF channels, against a local mean rather than a
  fixed grey;
- training should cover both polarities from the start.

**Forgetting is real and fast.** Plain fine-tuning on dark mode wiped the old skill (97% to 0.4-7%) while learning
nothing, so the loss comes from the new practice itself, not from making room for a new skill. In v1, any learning
after the first training has to be protected.

**Replay protects completely; density protects partly; clumping does worse.**

- **Replay:** with half of practice on the old screens, the old skill held at 95.8-96.3% (from 97.2-97.9%).
- **Density per weight:** kept 79.5% and 29.8% of the old skill, far more than plain (7.0% and 0.4%), with no replay
  needed.
- **The owner's clumped version:** kept less than density per weight (45.2% and 4.3%). A likely reason: gathering
  importance into whole units blurs it, so a unit's unimportant weights become stiff and its important ones too
  loose. The melting rule fired 4 times a seed, because dark mode never stopped stalling.

This was one task, with 800 updates and two seeds, so it is a first answer, not a final one: clumping might do better
on a task that can actually be learned.

## What it means for v1

- **Continual learning:** replay of old skills is the base. Density per weight is a cheap extra where replay data is
  scarce. The clumped density map, as built here, does not go in.
- **Dark mode and low-contrast buttons** need a polarity-free fovea (ON/OFF channels against a local mean) trained on
  both polarities from the start. Adding it later by fine-tuning does not work on this design.
