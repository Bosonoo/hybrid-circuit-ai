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
