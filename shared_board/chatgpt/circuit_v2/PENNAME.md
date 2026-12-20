# Writing the answer already in progress

PENNAME asks whether the same unfinished answer can become visible ink. The simulated host replaces the keyboard with a writing surface after the circuit opens an editor. The machine never sees a string to copy in this branch. It receives the pending contact of the same word piece it was about to type. It knows where the virtual pen is by looking for a coloured square on an 800 by 450 RGB surface.

[The three commitments](LEDGER.md) include the PENNAME registration, the case lock and the first measurements. [Original page experiment](BOOKPLATE.md) explains why the user asks the same question about three different pages.

## What did the writing?

The training examples are 26 capital letters and one space, each demonstrated in isolation for 96 ticks on a five by seven design grid. A ridge fit of size 0.0001 learns position, free displacement and pressure from a constant, the linear clock and 30 sine and cosine pairs crossed with 27 orthogonal drives. Four more coefficients learn a return toward the observed position from perturbed demonstrations, using 0.85 of the displacement as target. That gives 8,374 coefficients. The basis rotation and sampled positions depend on seed. These are three versions of a small, highly structured rendering method. They share the demonstrations and have nearly equivalent solutions. They are weak evidence for variability during learning.

The clock, uppercase fold, pitch counter, colour detectors, two pitch marks, six-pixel speed limit and pressure hysteresis at .65/.35 are supplied. Markers establish the position and letter spacing once. A live RGB view supplies cursor feedback every tick. The surface changes each motion by a factor of .98 and opposing alternating axis offsets of .04 px. No ideal path, character raster, distance to target or correction from the examiner enters the policy. The fitted coefficients can encode individual strokes. There is no evidence of inventing a new alphabet or acquiring a person's style. One letter costs 1.92 simulated seconds at 20 ms per tick.

The isolated study supplies an active letter drive. In the reply study the established BOOKPLATE continuation supplies that drive, with its optical alphabet, marked menu, trained page-word selection, spelling apparatus and inherited hand. A single numerical state carries the older language tensors, spelling current, generator, hand, current contact, marker calibration, slot and phase. A completed cycle advances the active contact. The same recurrent body proposes the next piece after each completed piece. The body is held during the physical letter. It receives no typed comparison, document string or preselected solution. A wrong choice remains wrong. The print head tracks the hand and has no mechanism for checking the meaning or legibility of the completed word. We did not jointly train the selector and the two forms of motion. We supplied the surface change.

## Isolated result

| Seed | 32 px | 28 or 36 px | No correction at 32 px | No correction at changed pitch | Shifted drives | Off |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 48 | 48 | 9 | 9 | 0 | 0 |
| 2 | 48 | 48 | 8 | 7 | 0 | 0 |
| 3 | 48 | 48 | 9 | 8 | 0 | 0 |

Each count is out of 48. The last two columns scored zero at each pitch. There are 144 different random strings, each repeated in eight conditions. All 1,128 characters including spaces were correct at each spacing with feedback. Each inscribed glyph must have coverage and precision at least 90% within 2 px. Gaps and ink beyond the word are counted. There were zero held buttons at the end. Each full trial recovered ten consecutive actions from a mid-letter save, released on visible cancellation and held still on an inhibited blank. This uses a local serialisation round trip. The pressure branch that never presses has no cancellation opportunity. The experiment met the ordinary, changed spacing and drive-swap predictions. It is a motor result, independent of the language comparison.

## Reproduce

Use the research environment with Python, PyTorch and NumPy and an external root in `CIRCUIT_V2_HOME`. Use one thread each for MKL and OpenBLAS. The isolated study requires no language weights. The integrated study requires the original, live BOOKPLATE fits and matching completed book, visit and review records. The parent must be generated under the same pinned environment. Private data and arrays stay outside this tree. Repeated invocations check existing results. Use a new empty private root for the isolated trials if the software environment differs.

```powershell
$h = $env:CIRCUIT_V2_HOME
python -I -B penname_fit.py $h
foreach ($i in 1,2,3) {
    python -I -B penname_run.py $h $i
    foreach ($body in 'balladlarge','briefbase','equalres') {
        python -I -B penname_entry.py $h $body $i book
        python -I -B penname_entry.py $h $body $i review
    }
}
python -I -B penname_reader.py $h lettering1 --seeds 1
python -I -B penname_scores.py
python -B -m unittest test_penname
```

`penname_reader.py` renders a private, offline HTML replay in `private_readings`. It recreates applied ink from the actions, verifies the original navigation trace and ink geometry, and presents both correct and wrong replies. Page A, Page B and Blank hold the prompt fixed. The button marked Next missed reply includes the earlier failures. The viewer has no OS controls or network.

For replay, first hash the untouched case definitions and training code. Every reused navigation prefix must have the same visual and state evidence and identical action array as the original. The scorer replays the physical actions and checks counted marks, quiet time and held pressure. A return to a genuinely typed draft requires the preceding visit to succeed and both story pages to show their requested distinct character. Keep all twelve in the denominator. See `metrics/penname_training.csv`, `penname_trials.csv`, `penname_strings.csv`, `penname_isolated.csv`, the per-fit `penname_pages_*.csv` and `penname_delivery.csv` in the same folder. No paid time is assigned to this CPU experiment.

## All nine book panels

The local [viewer generator](penname_reader.py) checked all 1,296 requests, 144 per seed per family, against their original trajectories. The generated file remains outside Git. The replay control exercised every selection and the 440,123 marks from entries. These are repeating cases with swapped and hidden pages. They are not 1,296 independent reading problems.

| Family | Started | Faithful to chosen reply | Fully correct |
|---|---|---|---|
| 5M circuit | 99 / 51 / 69 | 99 / 42 / 60 | 73 / 27 / 40 |
| Matched residual GRU | 135 / 99 / 63 | 135 / 99 / 63 | 103 / 71 / 49 |
| 52M circuit | 108 / 36 / 60 | 108 / 36 / 60 | 81 / 31 / 38 |

The larger circuit accurately delivered all 204 started replies, but only 150 were complete correct visits. The smaller model had additional delivery failures. A hand can accurately reproduce a mistaken answer. No agent chose to switch tools in this test. The application changes when a reply becomes pending. To make all panels use `& $py -I -B penname_reader.py $h lettering_all --families balladlarge briefbase equalres --seeds 1 2 3` with the private files.
