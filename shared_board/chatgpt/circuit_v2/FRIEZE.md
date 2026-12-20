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

## How far did it get on its own?

[All 18 fits](metrics/caravan_fits.csv) restored update 100 and repeated the next ten with matching parameters and optimiser state. The [test results](metrics/caravan_panels.csv) include all four sets of 96 messages for each fit. Actual drawing is scored on the new chronological instructions. Each seed sees the same 48 requests and 48 waits. The refusals carry the same words as the requests apart from the negative instruction. One direction and its opposite share a character, location, wording and layout. The [checks](metrics/caravan_decisions.csv) compare complete visits rather than selecting the best fit.

|Body|Completed with parallel storage|Completed with serial storage|Both orders, serial, out of 24|Unrequested drawings, serial, out of 48|
|---|---|---|---|---|
|52M circuit|11 / 20 / 26|33 / 31 / 47|15 / 13 / 23|8 / 5 / 6|
|Small circuit|28 / 24 / 20|40 / 36 / 42|19 / 18 / 21|9 / 0 / 8|
|Matched small GRU|25 / 23 / 26|41 / 31 / 37|20 / 14 / 18|2 / 22 / 0|

- Positive deliveries improved on every paired fit. I expected at least 12 more on all three larger fits. The second gained 11. Only the third reached 40. The smaller circuit did better on two seeds, and the GRU also gained. The comparison supports a serial route for these ordered drawings. It gives no general circuit or scaling advantage.
- The hand read 1,728 of 1,728 physical trial messages exactly. Of 864 drawing requests across arms, 541 passed, identical at either tolerance. Of 864 requests to wait, 92 produced marks. The pen began 924 drawings, with all 924 mid-stroke copies and immediate cancellation checks passing. No final hold or travel mark. These totals mix repeated inputs and controls. Many answers were well-drawn mistakes.
- Every serial fit got 48/48 positive orders on the earlier templates. Some still missed refusals. On the explicit reverse messages **all 18 fits got 0/48**. The circuit often keeps the places in the order they arrive. It has yet to show that it can reliably put them in story order.
- Cutting the language context on fresh orders gave 37, 0, 45 correct on the large serial fits, with 48, 0, 48 incorrect attempts on requests to wait. The uniform draw or wait choice makes raw success on positive cases misleading. These are decision probes without a pen rollout.

### Inspect a real trace

```powershell
& $py -I -B caravan_scores.py
& $py -I -B frieze_view.py $h caravan_first --arms full drift rotate
& $py -I -B frieze_view_check.py $h caravan_first
```

Open `private_readings/caravan_first.html` under the private root. It contains 336 replays across 1,074,844 simulated ticks, including 116 misses. Start with any request or jump to errors. [Creation](frieze_view.py) verifies the movement file, plays every actual command in the simulator and checks the resulting page. [Optional Node check](frieze_view_check.py) steps through the local [player](frieze_view.html), compares the final paper with the expected hash in every trial and checks seek and playback using an in-memory display. Timing in this player is for review. It does not measure real-time inference.

## CARAVANR • change the practice descriptions

A single revision of the lesson generator. [CARAVANR cases](caravanr_cases.py) retain all requested end states and vary how a request is put. One fourth of the lessons describe the trip backwards. The 480 evaluation messages cover three prior sets and two additional sets. The original and revised fits both face them. Preserve the architecture and teaching budget, including the same supervised fields on refusals. Reading lengths can change. See the [training code](caravanr_train.py), [test](caravanr_run.py) and [scoring](caravanr_scores.py). All 18 revised fits and their controls are now complete.

```powershell
foreach ($f in 'balladlarge','briefbase','equalres') {
  foreach ($i in 1..3) {
    & $py -I -B caravanr_train.py $h $f $i
    foreach ($rule in 'parallel','serial') {
      & $py -I -B caravanr_run.py $h $f $i $rule --prior
      & $py -I -B caravanr_run.py $h $f $i $rule
    }
  }
}
& $py -I -B caravanr_scores.py
```

### The changed lessons did not solve reverse order

The stronger serial method often drew a good panel when asked for the next place in order. The same circuit failed to draw the story in the right order when a person described the ending first. The revised course retained the original trip labels and replaced the text of the lessons. Contact counts rose from 28,536 / 28,635 / 28,707 to 31,982 / 32,056 / 32,242 per epoch. Stated counts for each panel are out of 48, in seed order 1, 2, 3. The unfamiliar chronological columns measure the actual hand. The earlier familiar and two backwards columns measure choosing the full plan. The prior weights completed 48 familiar and zero on the two backward panels for every serial fit.

| Serial body | Earlier unfamiliar, before → after | Additional unfamiliar, before → after | Familiar now | Backwards now | Second backwards now |
|---|---|---|---|---|---|
| Large circuit | 33/31/47 → 35/41/42 | 36/24/30 → 29/25/28 | 43/48/47 | 0/0/0 | 0/0/0 |
| Small circuit | 40/36/42 → 41/41/32 | 34/26/26 → 26/29/21 | 45/42/37 | 0/0/1 | 0/0/0 |
| Small residual GRU | 41/31/37 → 34/36/31 | 30/28/22 → 14/33/34 | 39/38/38 | 0/0/0 | 0/0/0 |

The large serial circuit moved during 6/10/0 of the 48 waits on the first unfamiliar set and 3/9/0 on the second. The matched GRU moved on 8/26/0 and 7/29/0. On the two backwards sets the parallel larger circuit could sometimes choose a different order, scoring 0/3/25 and 3/1/13. Its chronological deliveries suffered, falling to 7/17/28 on the first panel and 8/8/7 on the other. A whole claim needs all the tests for one fit.

There are [144 panels](metrics/caravanr_panels.csv) including the old fits on the additional wordings and the control disconnecting contextual inputs. All 54 physical panels had identical counts for correct choice and delivered picture. These 5,184 executions include waits and repeated variants. The already calibrated hand was adequate on this paper. I predicted an improvement of at least four on two larger serial fits, seen on only one. As expected, there were inappropriate marks and large serial reversal scores below half. The small GRU gained on one of three original unfamiliar sets. [Per-seed decisions](metrics/caravanr_decisions.csv) and [course exposure](metrics/caravanr_exposure.csv) give the gains and regressions. No fit met the joint threshold. A separate [wiring test](SWITCHYARD.md) asks whether the order itself can become changeable.
