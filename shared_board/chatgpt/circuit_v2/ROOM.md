# Seeing a window and controlling the hand together

A moving window on a synthetic 1280 × 720 image tests something the small simulator cannot. Can the same agent find what it should look at and still press accurately after the whole view moves? Every tick includes the pixels, elapsed time, freshness and actual body. The simulator never chooses the next target or translates an error into a movement. All outputs stay inside the simulation.

## What happened to duplicate windows

The narrower search in [the first moving window study](PANE.md) fixed 125% duplicates, then failed on three of eight histories at the original size. All eight detailed observations went to the same location. The equally valid other window ranked 11th, 14th and 13th. The rejected key proposals persisted for 364 ticks, and the fast links changed on 107. At 125% the opposite happened. Three-pixel spacing retained the right spot and nine-pixel spacing suppressed it.

[SITES](sites.py) retains eight candidates with nine native checks each at all three sizes. It uses the smaller comparison only at a five-pixel pattern period. The two-pixel overview samples every second pixel, making that odd period particularly sensitive to a one-pixel shift. [Search measurements](metrics/site_search.csv) count all 48 original observations per fit and the 672 development images per fit. [Misses](metrics/site_misses.csv) include the rank, occupancy and measured response. Mark location is examiner-only. A visible marker laid out by the simulator is still a strong assumption.

## Which capacities are in one checkpoint

| Variant | One change | Additional coefficients | Live scalars |
|---|---|---:|---:|
| UNION | Add the learned ambiguity check to the interrupted hand and speed calibration | 1,221,394 | 21,817 |
| VISTA | Same hand plus measured marker, inverse filter, location competition and remembered aperture | 1,223,446 | 21,824 |
| ROOM | Two coefficients relating title lighting to a vertical offset | 1,223,448 | 21,824 |
| QUIETINK | Two coefficients checking whether there is measurable ink before amplifying shape | 1,223,450 | 21,824 |

All retain the active 5,009,543 parameters of each original CFB fit. The [checkpoint table](metrics/room_fits.csv) gives fingerprints, exact parents and shared parameter counts. The 144 common tensors of the UNION sources have to match exactly after excluding specific differing components. The next assembly checks 145. A second inference model is never retained. The 6,144 mutable links and 48 feedback cells are included within one state. No new answer generation or physical steering was trained in these assemblies. The prior reading, actuation and language supervision all still apply.

## White space can invalidate the whole visit

On the first FOCAL fit, bilinear 125 and 150% each gave 24/24 correct window locations and 0/8 complete histories. In [the actual page transcripts](metrics/room_whitespace.csv) the circuit substituted letters for 128 and 133 of 152 spaces. Its 732 other characters were correct each time. The optical correction restored the first character but normalisation then amplified the residual light inside an empty cell.

[QUIETINK](quiet_ink.py) uses the existing contrast at the mark and RMS contrast inside the attended 8 × 16 patch. Its threshold comes from random sparse marks and quiet light with no text. It can suppress this current. The old classifier must choose a character. The [isolated optical exam](metrics/room_glyphs.csv) presents the correct scan position and excludes movement and speaker decisions. It repeats the same cells at opposite polarities and two contrasts. The 66 drawn forms include an end marker. [Wrong characters](metrics/room_glyph_errors.csv) count missing as well as confused letters. Use full visits in [pane results](metrics/pane_visits.csv) for action claims.

## Graphical visit

The user appears on three timed paper pages plus one printed instruction. The user opens and closes their own pane. The model must type two acknowledgements and a last answer, read the request, select the launcher, pencil and two paints, and leave the correct ink. The simulator uses a four-step graphical interface and a fixed drawing area. The accepted picture vocabulary and five-stroke shape basis are inherited from [TWO](TWO.md). There is no real Windows shell, arbitrary text layout, or claim of original unconstrained art.

[The surface](room_world.py) has a coloured registration mark twenty pixels above the 128-pixel application. The owner uses the same pattern without tint in the sheet itself. The new two-coefficient fit learns whether the sensor should look lower. The colour and title geometry are supplied conventions. Training uses location labels. Physical deltas cross window edges freely. The host may release and count an out-of-area press. An unverified press or a movement on a protected request is a failure. Every episode begins with the simulated pointer inside the graphical region except in the deliberate outside-start stress. A perfect crop and removal of the tint response are paired controls.

[The examiner](room_test.py) runs 1,350 graphical ticks plus three 160-tick owner stages and 56 ticks for reading. The registered first eight layouts generate four histories each, opposite pigment order, a refusal and an unknown word. No state reset within a history. It logs the raw and applied buttons, motion, field selection, press timing, forbidden proposals, every typed answer, retained facts and independently reconstructed strokes. A shortened integration fixture has no behavioural score. The ten-step continuity and two-restart evidence from [the narrow simulator](LAGOON.md) is a separate test.

## Experience with a different typeface

[PROOFREAD](proofread.py) copies the ECHO teaching surface into the larger marked display. The circuit sees shuffled familiar glyphs, presses physical keys, then sees the actual resulting glyph in a different typeface. It can change the existing 64 × 8 temporary contacts. It receives no font ID. The blank, delayed and shuffled acknowledgements and erased contacts test causality. Requiring 64 supervised cards remains a limitation. The synthetic six-tick example timing and acknowledgement mark are supplied. A full score needs both the physical events and later answers to succeed.

## Reproduce

Use [the shell environment](COMMANDS.md). The code below also gives invocations for registered tests still in progress. Private output names are write-once. Only completed data files enter reports.

```powershell
foreach ($i in 1,2,3) {
    & $py -I -B -u join_union.py --checkpoint "v2range$i/u000600.pt" --optics "v2unique$i/u000600.pt" --name "v2union$i"
    & $py -I -B -u site_probe.py --checkpoint "v2focal$i/u000600.pt" --name "v2sitesearch$i"
    & $py -I -B -u join_vista.py --checkpoint "v2union$i/u000600.pt" --optics "v2focal$i/u000600.pt" --study "v2sitesearch$i" --name "v2vista$i"
    & $py -I -B -u fit_room.py --checkpoint "v2vista$i/u000600.pt" --name "v2room$i"
    & $py -I -B -u fit_quietink.py --checkpoint "v2room$i/u000600.pt" --name "v2quietink$i"
    & $py -I -B -u ink_probe.py --checkpoint "v2quietink$i/u000600.pt" --name "v2contrast$i"
    & $py -I -B -u joint.py --checkpoint "v2union$i/u000600.pt" --tests short ghost --device cpu --name "v2unionreshort${i}cpu"
}
$modes = 'single nearest125 nearest150 bilinear125 bilinear150 duplicate125 duplicate150 twins125 twins150 duplicate missing foreign foreign125 foreign150 clipped bicubic125 bicubic150 duplicate_cubic125 duplicate_cubic150'.Split(' ')
foreach ($v in 'vista1','quietink1','quietink2','quietink3') {
    & $py -I -B -u pane_trial.py --checkpoint "v2$v/u000600.pt" --split check --tests $modes --name "v2pane${v}checkfull"
}
foreach ($arm in 'main','narrow','offset_off') {
    & $py -I -B -u room_test.py --checkpoint v2room1/u000600.pt --split check --mode $arm --name "v2towerroom1check$arm"
}
foreach ($i in 1,2,3) {
    & $py -I -B -u proofread.py --checkpoint "v2quietink$i/u000600.pt" --split check --name "v2proofread${i}check"
}
& $py -I -B -u -m unittest discover -s . -p 'test_*.py' -v
& $py -I -B -u report.py
```
