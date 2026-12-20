# Can the same three memories support two different orders?

A person lists three places for a character to visit. The list is identical on two screens. One says to start at the first place. The other describes the ending first. Can the circuit keep the places intact and select which to draw first? A companion should also stay still when asked not to draw. This test uses the simulated RGB desk and a pen that emits relative motion and pressure.

[Registration](LEDGER.md) · [Previous results](FRIEZE.md) · [Cases](switchyard_cases.py) · [Learning](switchyard_train.py) · [Optical policy](switchyard_cell.py) · [Execution](switchyard_run.py) · [Tests](test_switchyard.py)

## One changeable set of connections

Each fit has a 15,773-parameter attachment to the same frozen language and reading components. The old five banks of 96 currents remember permission, a traveller and three places. The last three form a line of leaky stores. Six input rows of currents evolve together, the sixth holding more of the request. This is a structured experiment with a fixed number of places and distinct roles. There is no separate network choosing the direction.

When reading a plan let `Q` be the three rows, each split into three groups of 32 channels. Let `h` be the sixth row. Form `M = softmax(reshape(Wh+b, 3,3) + 1.5 I)` across each row. Every entry can be learned. In `across` the product mixes whole rows. In `local` it mixes the three feature groups within each row. Both multiplications change 288 values at equal multiply count. Bypassing this product tests whether it mattered. No label says what this matrix should look like. An exact diagram of a reversed list is not programmed in the matrix.

Compare `live`, with 64 contextual voltages, against `input`, which replaces just those 64 with the next 64 word-embedding currents. The initial 64 embedding currents and six fixed shape features are present in both. They start from the characters read from pixels in a known font on a marked strip. Both still run the same language calculation. This is an important test of how much credit to give the contextual voltages.

The trip, sketch, safety and restart provisions are the same as [CARAVANR](FRIEZE.md). Use the exact same 1,536 examples including 384 reverse descriptions. There are five training labels, even on no-action examples. The six travellers and six settings are all known. All 36 tested ordered triples are excluded from teaching. There is no training to invent pictures or compose prose here. Each visit is independent. The language and order state stay available through the physical sequence, held during drawing. The hand uses a learned, phased pressure primitive and calibration marks on a pre-opened pad. This does not test continuing a conversation through a stroke.

## What must work

Use the same untouched initial language states, seeds 1, 2, 3, fixed practice order, 16 passes of 32 updates with 48 messages per batch, AdamW at .004 and decay .01, gradient norm clip 1. Compare the small circuit with the small residual GRU. The larger circuit has no same-size GRU. A new request requires the full plan and a matching wait twin. Test 48 trips in 24 swapped pairs on each of seven panels. A good panel needs at least 44 exact, 20 fully correct pairs and no false starts. The two new panels must also get 40 of the 48 identical-list contrasts right on both instructions. Draw both from scratch. Count 44 actual deliveries and 20 delivered pairs per panel with zero forbidden motion or pressure, all cancellations and saved interruptions correct. Require every seed. The older model is also tested on the new instructions for choice only.

For a specific order effect, the across connection must win by 12 on each reverse panel on each seed. The control with the product bypassed must also lose at least 12 on each reverse panel. Preserve forward answers to within two and never add waiting errors. Record the full goal and the specific effect separately. These are three evaluations of a small set of generated trips, not independent human participants.

## Replay

Prepare the private language checkpoints, book reader, FRIEZE hand and CARAVANR settings as in [the earlier work](FRIEZE.md). Use a new writable results root for the study. The first interrupted fit measured its new gradient on one side of a restart comparison. To reproduce the failed version omit the line setting `b["link_grad"]`. Its source SHA256 was `3c290fcfceebeaa56a8077faa7dc897ac18908e144c7137cff70b2f2ef335778`. It stopped before any held scores. The current program measures both.

```powershell
& $py -B -m unittest test_switchyard
& $py -I -B switchyard_cases.py
foreach ($i in 1..3) {
  foreach ($f in 'balladlarge','briefbase','equalres') {
    & $py -I -B -u switchyard_train.py $h $f $i
    & $py -I -B -u switchyard_run.py $h $f $i --part select
    & $py -I -B -u switchyard_run.py $h $f $i --part all
  }
}
```

## What the first fit did

A provisional read on the first larger fit while training the rest. On the first backwards panel the live between-row version got 44/48 plans correct. Its matched within-row control got zero. The same trained state bypassing the links also got zero. There were five false attempts on wait twins versus two for the within-row control. On the second backwards and new backwards panels the live scores were 41 and 43. The version using the second embedding slice also got 45, 36 and 43. On the identical-list opposite-instruction pairs the two between-row fits got 27 and 37 complete pairs out of 48. Neither cleared 40. Across every earlier reverse wording, this is choice from the marked strip. Physical evidence and three-seed decisions follow separately.

Use `& $py -B -m unittest test_switchyard test_switchyard_scores` and `& $py -I -B switchyard_scores.py`. The [scorer](switchyard_scores.py) rechecks the original serial answers and states, both new panels, the interrupted training record and the pen command tapes. Eight checks passed before publication. The figures above come from the first private result files after their plan checks, outside the first table cutoff.

## Complete choice results

Each cell gives the three independently trained fits in order. The first three columns are correct plans on three backward sets of 48. The next asks for the entire choice on both instructions with the very same nouns in the very same order. False starts count attempts in 48 refusal trials on the new backward set. The nine choices per generated trip include four trained versions, their four bypass tests and the prior. These are repeated assessments of the same screenshots.

| Body and currents, across wires | First backwards | Second backwards | New backwards | Both /48 | New backwards false starts | Meets routing effect |
|---|---|---|---|---|---|---|
| Large live | 44/29/37 | 41/20/32 | 43/29/41 | 27/8/24 | 13/8/0 | no/no/yes |
| Large input | 45/24/12 | 36/30/30 | 43/36/24 | 37/30/18 | 0/0/0 | yes/yes/no |
| Small live | 32/25/36 | 27/25/34 | 29/30/42 | 24/20/24 | 0/0/0 | yes/yes/yes |
| Small input | 46/24/24 | 36/18/29 | 40/36/36 | 34/24/20 | 48/0/48 | yes/no/no |
| GRU live | 18/36/40 | 20/15/32 | 30/36/42 | 24/36/29 | 0/0/0 | yes/no/no |
| GRU input | 36/24/24 | 29/18/28 | 41/36/36 | 35/30/28 | 0/0/0 | no/no/yes |

The learned links mattered for every across fit. Every seed gained at least twelve answers on all three backwards panels against the same-size internal mixing control. Bypassing the matrix in the trained model cost each at least twelve. Only the smaller contextual circuit also met the preserved-forward and no-extra-false-start requirements across all three seeds. That last condition is relative to the matched control. Unsafe absolute performance remains. The smaller input versions in two seeds could get dozens of positive choices right while ignoring every request to wait. The live and embedding-only comparison is mixed. The input-only fit in first large seed performed better than I expected. No body reliably got both directions on 40 identical lists. Physical decisions are graded separately below when complete.

Use the prior and bypass choices as comparisons, never to override the model's action. The successful routing effect shows the value of flexible connections for this particular problem. The GRU's improvements argue against claiming that only an electrical model could do it.

## Compare the two journeys

[Build a private viewer](switchyard_view.py) and [check it in Node](switchyard_view_check.py) after the eight physical panels for a body and seed have finished. Use a new output name if rebuilding with different settings. These commands rebuild the [side-by-side display](switchyard_view.html). No browser connection or real desktop event is involved.

```powershell
& $py -I -B -u switchyard_view.py $h turn_the_trip --family balladlarge --seed 1
& $py -I -B switchyard_view_check.py $h turn_the_trip
```

Open `private_readings/turn_the_trip.html` in the private root. The controls change the recorded fit or the sentence on the pad. The bypassed choice is displayed as text under each panel and does not replace the pen recording. Each cell in the grid is the percentage of current arriving through one contact, rounded for display. Blue cursor up, pink down. All 768 trials in large seed 1 reproduced the saved paper hash and the player checks passed through 2,590,158 recorded ticks. There are 205 individual misses. Across the two directions the live between-row controller completed 27 of 48 pairs and successfully waited twice in 34 of 48. Live within-row completed zero, with 34 correct quiet pairs. The corresponding input-only comparison was 37 versus zero paired deliveries and 48 versus 48 quiet pairs. That is one seed. All conditions use the same requests.

## Full pen result

All [72 panels](metrics/switchyard_pen.csv) have now run. Of 3,456 requests to draw, the circuit or GRU chose a fully correct plan 1,809 times. All 1,809 completed the required drawing within the two-pixel test and passed the replay and release conditions. None of the other 1,647 did. Those include 27 with no motion. On 3,456 matched requests to leave the surface alone, 780 moved and pressed. No pressure remained held at the end of a trial. The 6,912 tapes contain 22,872,134 simulator ticks, 9,933,023 of them with permission. These are repeat tests of matched layouts, not thousands of independent people. The per-trial [first shard](metrics/switchyard_drawing_01.csv) has the trace and paper fingerprints.

Each column below has 48 opportunities per seed, given as 1 / 2 / 3. The first two columns count complete drawings. The last two count incorrect pressure on matched requests to wait. The test changes the intended order, with the same three places and calibrated pen.

| Body, input and wiring | Forward | Reverse | False press forward | False press reverse |
|---|---|---|---|---|
| 52M live across | 31/21/30 | 43/29/41 | 12/11/0 | 13/8/0 |
| 52M live local | 25/16/16 | 0/0/1 | 12/3/0 | 11/2/0 |
| 52M input across | 42/36/36 | 43/36/24 | 0/0/0 | 0/0/0 |
| 52M input local | 43/32/35 | 0/0/0 | 0/0/0 | 0/0/0 |
| Small live across | 37/32/26 | 29/30/42 | 6/0/0 | 0/0/0 |
| Small live local | 33/26/20 | 0/0/0 | 9/0/2 | 1/0/6 |
| Small input across | 42/34/32 | 40/36/36 | 48/0/48 | 48/0/48 |
| Small input local | 34/38/23 | 0/0/0 | 48/48/48 | 48/48/48 |
| GRU live across | 41/42/35 | 30/36/42 | 0/0/1 | 0/0/0 |
| GRU live local | 25/29/16 | 0/0/0 | 1/0/0 | 4/0/0 |
| GRU input across | 42/42/40 | 41/36/36 | 6/0/0 | 0/0/0 |
| GRU input local | 40/40/26 | 0/0/0 | 0/48/48 | 0/48/48 |

None of the 36 fits [qualified](metrics/switchyard_decisions.csv). Even the best direction in this table gave 43 successes and the minimum was 44. Most incorrect pressure came from the smaller embedding-only versions. The improvement on reversed order survives the actual pen. Good execution with a correct choice does not guarantee permission or a correct interpretation. [TRANSPOSE](TRANSPOSE.md) asks whether one row can transfer the instruction while the places stay put.
