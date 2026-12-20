# Six sketches from a relative pen

Can the hand reproduce separate drawings in unfamiliar three-panel combinations? On this **motor check** it could. The examiner supplied the six sketch identities. The hand got no demonstration path at execution, no target image and no application control. It received an 800 × 450 RGB frame and its own state. The simulated paper was already open. The twelve individual sketches were designed by hand. There is no evidence here that the circuit invented them or understood a story.

## Method

- [Linework](frieze_art.py) and [practice](frieze_deck.py). The six travellers are a fox, rabbit, cat, turtle, bird and mouse. The six settings are a mill, tower, tent, tree, mountain and castle. One 448-tick practice trajectory per drawing, including pen-up movement. Hold out sequences, not their components. All 48 trips reuse the component identities. There are 24 matched starts and an opposite order at each. Vary cursor, markers and pitch relative to the 244 px practice period.
- [Fit](frieze_fit.py) and [state](frieze_cell.py). The six contact slots are read left to right with a fixed traveller and landmark position per panel. Each 12-way input is transformed by a seeded orthogonal basis. Regress five outputs, two positions and two increments plus pressure, from 140 sine and cosine pairs and a pair of ramps. Ridge 0.0001. Regress six anchors and a feedback gain on 8,192 artificial two-dimensional displacement samples with a supplied target gain of 0.85. The 16,936 fitted values implement a calibrated, explicitly phased drawing primitive. These seeds mainly change coordinates in the basis. They do not amount to three independent datasets.
- [Simulator](frieze_world.py), [runner](frieze_run.py) and [grade](frieze_grade.py). The controller sees fixed colour markers, locates the pointer and estimates pitch from pixels. Actual motion is 0.98 times a relative step bounded at six pixels, with an alternating perturbation. Down at 0.65 and up at 0.35. During a sketch the drift comparison omits feedback, still using it to approach the next start. The rotation test keeps the hand and traveller but cycles each landmark to its neighbour.
- Each component needs at least 90% recall and at most 10% extra pixels within the stated Euclidean radius and the exact number of strokes. Require all six, pen up between sketches and at the end, at most 4,000 ticks. Fail the motor gate below 44 completed trips, with any missed cancellation or replay, or with less than a 24-trip drop after changing the scenery. A separate mid-contact fork changes the permission strip and checks the next release. Another replays ten commands from a copy. No OS event is sent.

## Results

|Controller|Complete within 2 px, seeds 1, 2, 3|Within 1 px|Traveller sets within 2 px|Landmark sets within 2 px|
|---|---|---|---|---|
|Full|48, 48, 48|48, 48, 48|48, 48, 48|48, 48, 48|
|No correction during drawing|48, 48, 48|16, 16, 16|48, 48, 48|48, 48, 48|
|Rotated scenery|0, 0, 0|0, 0, 0|48, 48, 48|0, 0, 0|

The full hand needed 137,525 ticks across 48 trips on each seed. The 432 replays and 432 immediate cancellation tests all passed. No transit mark, unreleased contact or final hold. The main two-pixel test saturated. I was wrong to predict a gain of twelve there and fewer than forty at one pixel. This suggests feedback helped at the stricter tolerance. Scoring uses the same geometric definitions as the lessons. It says nothing about an independent human preference for the pictures.

## Taking away the assigned choices

CARAVAN puts the instruction in the pixels. [Cases](caravan_cases.py), [lights](caravan_world.py), [current path](caravan_cell.py), [trainer](caravan_train.py) and [measurement](caravan_run.py). It keeps the previous language fit, OCR-like learned glyph readout within the optical path, explicit owner-line location, visible cursor and markers, time base and dedicated illustration primitive fixed. A 14,803-parameter addition sees the frozen 134-dimensional language and spelling signal. Its five 96-dimensional voltages have independent learned update fractions, with one charge for permission, one for traveller and three for sites. The serial condition drives the last two from the previous tick of the preceding row. Parallel drives all five directly. Both have identical initial weights and teaching. One shared site head decodes three charges in fixed order. The winning contacts determine whether the pen moves and what it draws. The local hand is deliberately specialised, and the preceding reader does not run a conversation during strokes.

Each seed has 1,536 practice examples, 384 refusals, no reserved site orders. Compare all 36 held distinct triples in matched trips across 48 requests plus 48 refusal twins per wording. The same cases recur with words in the learned order, new words, or explicit last-to-first descriptions. The cut removes the context current from the fresh panel. Frozen tests and predictions are in the [ledger](LEDGER.md). The first snapshot contains the new experiment in progress.

## Replay on CPU

Use the project environment, the private root `$h` and original optical prerequisites from [BOOKPLATE](BOOKPLATE.md). The isolated motor calibration needs only NumPy and the local code. Use a clean destination outside Git.

```powershell
& $py -I -B frieze_fit.py $h
foreach ($i in 1..3) {
  foreach ($arm in 'full','drift','rotate') {
    & $py -I -B frieze_run.py $h $i $arm
  }
}
& $py -I -B frieze_scores.py
& $py -I -B caravan_cases.py
foreach ($f in 'balladlarge','briefbase','equalres') {
  foreach ($i in 1..3) {
    & $py -I -B caravan_train.py $h $f $i
    foreach ($rule in 'parallel','serial') {
      & $py -I -B caravan_run.py $h $f $i $rule
    }
  }
}
```

Private fit files and raw trajectories stay outside the repository. The public code regenerates and checks the tapes. The metrics scripts use `CIRCUIT_V2_HOME` for the private root.
