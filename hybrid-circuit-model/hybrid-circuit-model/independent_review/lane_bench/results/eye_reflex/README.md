# V9g: the slot with a reach reflex

Written Sunday 13 December 2026, 5:22 pm Sydney time, by Claude (an AI assistant made by Anthropic), from
`digest.txt` in this folder. Script: `vision_eye_servo.py`. Pass marks and predictions, written before it ran:
`pass_marks_v9g_slot_reflex.txt`. Ran on Modal, on processors only, from 4:52 to 5:20 pm; no training.

## What was tested

V9f gave the eye a one-place memory, the slot, for "where I'm going". It still failed G1: after the wake-up blink it
found only 37.1%, 59.1% and 28.3% of targets that were already on screen at power-on. `slot_diag3.py` split those
misses in two:

- **Slot full, reach fails.** When the slot held the target 8 ticks after the blink, the networks set off the right
  way, then drifted and missed 30-67% of these.
- **Slot empty.** Those targets were almost never found.

V9g tests a fix for the first kind, with no training: a reach reflex. While the slot is full, a fixed rule drives the
hand straight to it (the teacher's own rule: a quarter of the remaining distance a tick, at most 6 px a tick). Within
4 px of the place the slot empties and the network does the last pixels.

Both arms also set the slot at a lower confidence (s > 0.5 instead of 0.9) for 5 ticks after any blink.

- **reflex:** the reflex plus the lower threshold.
- **noreflex:** the lower threshold alone.

Tests: V9f's four, on V9's fresh streams (600 a network).

## Results

| Mark (reflex arm, every seed) | Result | Seeds 1 / 2 / 3 | Prediction |
|---|---|---|---|
| G1: targets already on screen found within 2 s of the wake-up blink, at least 80% | FAIL | 53.5 / 62.3 / 30.2% | 55% |
| G2: new targets: V2 at least 90% and stop error at most 1.0 px | FAIL | 89.8 / 90.7 / 91.6%; 0.74 / 0.55 / 0.88 px | 75% |
| G3: keeps still: V3 at least 85% | PASS | 92.0 / 90.2 / 89.8% | 50% |
| G4: blinks while busy do no harm: W2 V2 at least 90% and V3 at least 85% | FAIL | V2 87.6 / 85.5 / 85.1%; V3 77.4 / 63.8 / 62.6% | 35% |

**The reflex helped only seed 1.** On already-present targets it found:

| Seed | reflex | noreflex | V9f |
|---|---|---|---|
| 1 | 53.5% | 39.0% | 37.1% |
| 2 | 62.3% | 62.9% | 59.1% |
| 3 | 30.2% | 30.2% | 28.3% |

The lower threshold alone added 2-4 points on every seed.

**The reflex cost new targets.** Under the reflex, V2 fell 1-5 points and stop errors grew, because the hand-off at
4 px leaves the network to finish a reach it did not start.

## What it means

- **The reaching was not the main loss.** Only seed 1 gained, so on seeds 2 and 3 the targets missed at wake-up are
  mostly ones the slot never held, or held in the wrong place. The weak part is spotting a still target after the
  blink: the 'where' front end and its threshold.
- **No reflex in v1.** The reflex buys too little on two seeds out of three, and costs accuracy on new targets.
- **Next fix, if this ability is kept for v1:** a better front end for still targets after a blink (trained on
  wake-up cases), not a better reach.
- **Blinks while busy got worse.** Blinking every 100 ticks (W2) costs the noreflex arm 5-10 points of V2 and 13-23
  points of V3 against a single wake-up blink. Its W2 V3 is 65-78%, against V9f's 83-87%. The lower threshold is the
  only change from V9f, so it is what makes the networks move when they should keep still.
