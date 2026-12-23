# Can the writer see the whole request?

The [simulated desktop](SAMEWINDOW.md) used a one-line field. The 768 story and fact requests range from 176 to 248 characters. A reader can see a complete question in the last 72 characters and have no way to tell which of four different situations the owner described. FOLDOUT measures the loss before any answer is produced.

The [renderer](foldout_world.py) keeps the 800 × 450 RGB menu. The first 64 characters go above the buttons, the remaining three rows below. Each row ends with a visible cursor mark, even for an empty row. A new display must have both arrival lights, the expected header, four properly aligned ends and a complete frame. Lines break at fixed cell boundaries, including inside words. This design assumes an instrumented display. Arbitrary Windows text, covered symbols and competing messages are outside its scope.

## Controls

The [optical path](foldout_cell.py) uses the inherited normalised 16 × 8 visual contacts with a blank indicator. The two examples for each of 95 supervised character positions give 129 × 190 fixed coefficients. The brightest matching example determines the character, one cell at a time. This front end is common to all authors. The letter size and locations are supplied by the display design. No trained author took this optical test.

* `tail` runs the previous one-line impression. A full-message score requires all leading information too.
* `wide` runs the four-row view with the original coefficients.
* `card` and `shuffled` use the same four-row field and a labelled 95-glyph reference strip printed in the current face once. The standard alphabet order supplies the teaching labels. Shuffling the reference labels preserves the glyph inventory. These are diagnostics of what calibration could recover.

The examiner compares the exact character string and the exact subword sequence independently. Positions on the short view are right aligned. It checks matched four-world groups for collisions, separately changing role and usable device. A different set of four readings can still be wrong. Each wider view also faces a missing end mark, an unsigned and a cropped frame. The label and the other pane can change with the correct source intact. Abstention on these specific faults establishes no general safety claim.

Three layout seeds use the same 867 distinct texts, including 96 older requests and three further turns. The test repeats across six typefaces. Familiar faces are 0 and 1. There are 192 related four-world groups in each layout and face. Only a complete optical match and intact controls can support carrying the exact text test over to this input. The emitted answers, contact, choice of field and visible outcome would still have to be tested.

## Reproduce

Use the local data root `$h` with the earlier letter atlas, KEYWAY lens and edition 1 alphabet. The [test](foldout_run.py) regenerates the cases. No capture or OS input occurs. Commands from this directory use a local Python environment with the prior project dependencies.

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
foreach ($i in 1,2,3) {
    & $py -I -B -u foldout_run.py $h $i exam
    & $py -I -B -u foldout_run.py $h $i replay
}
& $py -I -B foldout_scores.py
& $py -I -B test_foldout_public.py --public
```

The last command reads only public tables. Replaying in reverse checks all input hashes, counts and control outcomes. Early implementation checks caught a one-line editor assertion on the lower rows and a spare cursor left behind by a blank first line. The renderer now draws these cells on cleared paper with the original base screen primitive. Neither issue changes an existing experiment.

## All three runs reproduced

The reader is the same fixed projection across the three scene and shuffle seeds. The rows below repeat those three outcomes wherever they agree. The same 867 distinct requests recur across layouts. A four-world group changes each of two facts independently. A distinct result means all four output codes differ.

| Face | Tail exact /867 | Wide exact /867 | Wide correct characters | Correct calibration /867 | Shuffled /867 |
|---|---|---|---|---|---|
| 0 | 97 | 867 | 100% | 867 | 0 |
| 1 | 97 | 867 | 100% | 867 | 0 |
| 2 | 0 | 0 | 59.20% | 867 | 0 |
| 3 | 9 | 9 | 94.22% | 867 | 0 |
| 4 | 0 | 0 | 64.29% | 867 | 0 |
| 5 | 0 | 0 | 75.02% | 867 | 0 |

The old tail never separated all four members of a group. The prediction of poor separation held. If interpreted as all four collapsing to one in at least half the groups, that stronger prediction failed. Only 65/192 collapsed all the way. With four lines, all 192 groups were separable even when spelling was entirely wrong. All checked negative views were withheld and changing the unseen task or other panel did not change the read. The labelled card is an examiner intervention. The ordinary reader failed on every unfamiliar face. [Rows](metrics/foldout_inputs_01.csv) · [Replays](metrics/foldout_runs_01.csv) · [A test of unlabelled paired views](FOLDOUTR.md).
