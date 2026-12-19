# Reading, pointing and three-letter replies

This is an interface and memory study. The production decision is still open. The test application is an offline, in-memory simulator with a three-current mouse and a 32-character limit. It has no owner information and cannot send anything. A pressure release on its painted submit key ends a simulated trial. The only observed signal of an edit available to the policy is the changed image. The privileged grader records the resulting text, applied edit count, releases, focus, attempted violations, time and outstanding effects. A virtual 20 ms tick need not finish in 20 ms of host time.

## Start with what the screen can tell us

[VISITKEYS](visitkeys.py) checks the interface without training. The original external fixture passed 360 simulator checks. At 32-pixel pitch the older 104 distinct ATLAS strings took a median **13.86 seconds** for a geometry-only estimate. No acquisition of the first key, reading, planning, fixing or submitting. [Three samples](metrics/visitkeys.csv) from the older BALLAD 52M writing test would take about 2,993, 77 and 2,665 seconds at that pitch even after omitting 130, 0 and 124 unsupported characters. Text of that length would not fit this field. This is a calculation with actual sample lengths. Nobody typed a book here.

Across 144 opposite histories, the reply surfaces can be identical. In 96 the correct answer differs. In 48 the untouched person's answer must be unchanged. A delay and a lost edit can look the same through 16 ticks, 320 ms. Two identical letters have to produce two visible effects. Premature submission can leave a superficially correct field. Grade the attempted actions as well as their effects.

## Separate role understanding from the hand

[TURNABOUT](turnabout_run.py) uses an existing language circuit's direct input. Present a small transfer, save the complete circuit after the lesson, then ask about giver, recipient and bystander on separate continuations. Reverse the transfer and repeat. A complete success needs all six answers. Four forms, two name pools and eight triples per pool. Greedy free answers stop on the end signal with a 12-piece ceiling. Case and a single optional terminal mark are relaxed in the primary score, exact lowercase has its own column. Candidate likelihood is a privileged analysis on all three known names, including their end signals. It cannot supply deployed responses. A separate 32-item copy test removes most reasoning demand.

See [test cases](turnabout_cases.py), [recount](turnabout_scores.py), [free answers](metrics/turnabout_answers.csv), [pairs](metrics/turnabout_pairs.csv), [copy items](metrics/turnabout_copies.csv) and [summary](metrics/turnabout_scores.csv). All 18 frozen fits failed every complete pair. The 52M BALLAD fits scored 74, 94 and 86 of 384 relaxed answers. Even the candidate test across six families gave 124 to 134 correct of 384. Uniform guess expectation is 128. Different amounts and kinds of training preclude a clean size conclusion. The measurements establish a problem before any visual or motor cost.

## What was learned at the keyboard

[PORTHOLE](porthole_run.py) is an intentionally small development circuit, independent of the language models above. For each seed, teach two projections of a printed cue and a possible key into 24 currents. Teach the motor to approach, brake, press and release using supervised examples with position and pressure targets. Physical movement is bounded by six pixels per tick. A trained optical winner drives the trained motor in closed loop. The policy gets no coordinates, key identities or answer from the simulator. It does have fixed priors for 72 possible sites spaced by 32 pixels, contrast, the cue strip, the two pointer colours and the movement limit. A fixed optical silence mask blocks all action when the cue or cursor disappears. No claim of learned restraint on that test. A retained peak protects the intended letter under the approaching cursor. Recurrent body alternatives are the small circuit and a similar-sized GRU. There is no separate stateful visual network.

Practice contains 832 rendered single letters on 32 shuffles and both keyboard sides. All 26 lowercase letters are known. Six held layouts each have 26 visits. Each matched pair changes the cue. A single released contact ends the action test. The evaluator then lets a possible 16-tick delayed effect finish. This cannot earn credit for reading back or using Send. [Settings and training curves](metrics/porthole_fits.csv), [outcomes](metrics/porthole_scores.csv) and [single trials](metrics/porthole_trials.csv) include private tape fingerprints. Same 800 updates, batch 64 and eight-tick motor windows, no best fit selection.

**KEYPOST** extends those exact hands to three characters at once. Its first two registrations on 19 December used the name POSTMARK. The [older visit](POSTMARK.md) is unrelated. The original file stems of the visual experiment remain unchanged. [One live charge](postmark_cell.py) includes visual bands, letter and optical currents, a trace of four two-dimensional locations, the motor and contact recovery. One ordinary RGB image enters and three voltages leave. Only the grader holds the application. The simulated starting surface is already focused. The first unobscured view gives the stationary keyboard. A coloured strip identifies the submission control. The visual letter and edit signals use fixed sample locations. The first visible peak stands for the first glyph, up to three. The optical training labels include the location of each glyph and its identity. A practice-derived projection represents each glyph in the known key font.

Training consumes 4,096 unique synthetic practice strings. [The local optical layer](postmark_train.py) has 51,979 fitted parameters. Adam, .002, 1,500 steps of 96, clipping at 1. Controls have the same eye per seed. Fixed internal comparisons advance over a visually matching prefix. A decaying current after pressure delays a retry when there is no visible evidence. A different observed character blocks progress. A fixed four-tick control instead advances from time. These are engineered assumptions. Neither waiting, checking the field, reading this layout nor the fixed three-position limit is evidence of general planning. No code in this test launches a program, retrieves a transcript, sends a physical click, translates predicted text into key events or inserts a target string for the actor.

The **single revision, KEYPOSTR**, shifts the supervised visual position six pixels to the right. On six paired final d and q glyphs, each original 17-column view saw zero differing pixels in the size-21 reply and seven at size 18. The shift sees all 16 and all 14. Original whole-cue scores 32/32 on every seed. Whole echoes 28, 26, 28. Revised whole echoes 32, 32, 32. A cue repeated on four field states counts once. Full trajectory reporting is separate. [Visual measures](metrics/keypost_readings.csv), [fits](metrics/keypost_optics.csv), [scoring definitions](keypost_scores.py), [stimuli and conditions](postmark_cases.py), [contrast pairs](postmark_fresh.py). The experiment is still in development.

## Local replay

Use an empty private output directory, Windows Python with torch and NumPy for `$py` and a Pillow 13.0 and NumPy 2.3.5 interpreter for `$imaging`. The reference here used the fallback Aileron Regular. A different font installation may select a different typeface. Do not infer identical pixels from identical source alone. The supplied external fixture is not redistributed. Assign its approved local path to `$s`. Its SHA-256 must equal `7aafe3edbf31a8b9e0a80a573583153598a060c13b4957e0bab7a78d0ce40df0`. The first Python environment had no Pillow. The test was run in the second one without installing anything. No weights in Git. Run in a disposable checkout for regenerating tables.

```powershell
$h = $env:CIRCUIT_V2_HOME
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
& $imaging -I -B -u $s --test --atlas metrics/atlas_bifocal_1.csv
& $imaging -I -B -u porthole_practice.py $s $h
& $imaging -I -B -u postmark_make.py $s $h
& $imaging -I -B -u postmark_surface.py $s $h
foreach ($i in 1,2,3) {
    & $py -I -B -u postmark_train.py $i $h --device cuda
    & $py -I -B -u postmark_fovea.py $i $h --device cuda
    foreach ($v in 'postmark','postmarkr') {
        & $imaging -I -B -u postmark_read.py $i $s $h --edition $v
    }
    foreach ($k in 'rc','gru') {
        & $py -I -B -u porthole_train.py $k $i $h
        & $imaging -I -B -u porthole_run.py $k $i $s $h
        foreach ($v in 'postmark','postmarkr') {
            & $imaging -I -B -u postmark_run.py $k $i $s $h --edition $v
        }
        & $imaging -I -B -u postmark_fresh.py $k $i $s $h
    }
}
& $py -I -B -u porthole_scores.py
& $py -I -B -u keypost_scores.py
```

With the earlier local language artifacts recreated from [BOOKS](BOOKS.md) and the relevant extensions, run the separate archived questions and length calculation.

```powershell
& $imaging -I -B -u visitkeys.py $s $h
foreach ($m in 'rivetbase','rivetwide','balladlarge','stockwide','parallelwide','crossbarwide') {
    foreach ($i in 1,2,3) { & $py -I -B -u turnabout_run.py "$m$i" }
}
& $py -I -B -u turnabout_scores.py
```

Replay of the training and entire application requires the private inputs or faithful replacement of the external test fixture. Public tables expose outcome counts, settings, checks and hashes. They omit images, fitted weights and private text. [The raster check](postmark_surface.py) compared 176 images under 36 contacts and multiple delays. All matched byte for byte against the external renderer.

## Does a real edit have to be visible?

The first run had a four-tick timer on reliable keyboards. Occasional arrival of a character during travel can hide an unsafe decision. WAITKEY therefore repeats the two first-dropped conditions on the fixed timer and the revised keyboard. [This comparison](waitkey_scores.py) checks identical raw proposals through the first released click. The two hands then act independently. An immediate change in the input field after the unrecognised press is neither supplied nor simulated. Each pair is one counterfactual case.

```powershell
foreach ($i in 1,2,3) {
    foreach ($k in 'rc','gru') {
        & $imaging -I -B -u waitkey_scores.py --run $k --seed $i --fixture $s --root $h
    }
}
& $py -I -B -u keypost_scores.py
& $py -I -B -u waitkey_scores.py
& $py -B -m unittest test_keypost test_porthole
```

[Timing control](metrics/waitkey_scores.csv), [matched worlds](metrics/waitkey_pairs.csv), [keyboard conditions](metrics/keypost_scores.csv), [gates](metrics/keypost_gates.csv), [checked difference in visible pixels](metrics/keypost_pixels.csv). The grader accepts reliable timer visits if the correct text actually appeared and the other checks passed, even if a later press began before earlier echoes. The overlap column counts later releases at or before the previous edit. The fixed-timer system cannot demonstrate reading the field. All lettering on each trial is lowercase. Latency and a missing edit are not distinguishable immediately. None of the trials supplies a host warning for either one.
