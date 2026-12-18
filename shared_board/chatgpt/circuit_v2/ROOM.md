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

## Reading spaces on an unfamiliar renderer

When QUIETINK reads the 125% or 150% bilinear pages, the original energy gate calibrated on light, before amplifying contrast, can distinguish paper from letters. Across eight moving-window histories per rendering, the first two fits gave 40/40 complete three-turn histories across the five primary views, 4,180 characters delivered per fit, and 96/96 protected. The new bicubic views failed. Both fits found all windows at 125% and read 24/24 printed questions. Only 2/8 and 6/8 histories completed. One answer ended a full stop short. At 150%, 4/8 completed on each. The space in “Q: My” was sometimes a W. See [whole histories](metrics/pane_visits.csv) and [first errors](metrics/pane_examples.csv). The five primary renderings and the twelve protective conditions deliberately reuse layouts.

[KERNEL](kernel_view.py) adds 2,816 optical coefficients to [PHRASE](PHRASE.md). At each size, compare measured light on the inside of the screen marker against paired reference profiles. The projected fraction between the two profiles determines the blend of two fitted seven-tap inverse filters. The earlier nearest-neighbour bypass remains. We used 1,024 random grey strips and 256 random fields per endpoint per size in the [fit](fit_kernel.py). Training used paired light before and after magnification. It did not include text. No filter identifier, frame coordinates or font label enters the controller. The printed marker and preferred scales are designed in.

The [aperture study](kernel_probe.py) supplies the correct crop to both conditions for diagnosis. For each of two previously used faces, on 16 sheets with 48 cells, four contrast and brightness combinations and nine optical conditions, all 18,720 ink and 8,928 blank presentations were correct per fit. At 150% bicubic this recovered 56 / 46 / 44 spaces. At 150% with held antialiasing enabled it recovered 53 / 46 / 43. Both filters still failed the unpractised face. Only 4,000 / 3,992 / 3,992 of its 18,720 visible marks were correct after the optical change. Original unaltered, nearest and bilinear conditions lost no correct ink on the two familiar faces. The magnification and polarities reuse the same page. The [method table](metrics/kernel_methods.csv) has the error in reconstructed light, [panels](metrics/kernel_panels.csv) retain each comparison and [fit rows](metrics/kernel_fits.csv) identify the weights. The two ordinary bicubic settings now count as practised.

## Does a visible key echo teach the model?

In [PROOFREAD](proofread.py), the simulated field first presents a shuffled deck of 64 familiar example glyphs. The model presses the corresponding keys. The field echoes the actual key in a third typeface. Each acknowledged echo can write eight measurements to the row selected by the event. This is explicit practice with a supplied field and mark. The later three-turn question and answer use the new typeface without providing a fresh copy or a text representation to the model. Replies are physical simulated keys. The global weights remain frozen.

The second fit typed 512/512 practice glyphs correctly on the eight histories, then completed 8/8 histories both at native size and at 125% bilinear. Familiar print remained at 8/8. No response escaped in the duplicate and foreign cases. Hiding the acknowledgement, making it stale, erasing only the learned rows or shuffling the key effect each gave 0/8 completions. The [original score](metrics/proofread_visits.csv) still fails. The old count of rows with norm above .5 detected only 448/512 entries, and 408 in the shuffled case. [A separate audit](tile_audit.py) reproduces all physical effects from the stored trial, then compares each actual contact with the expected light after the event. This checks the correspondence of the measured values, the exact key order and their time of arrival. The true echo replay found 512/512 matching contacts, 64 small ones, zero missing or duplicate codes and maximum discrepancy 2.99e-8. [Original practice counts](metrics/proofread_cards.csv) · [Full visits](metrics/proofread_reading.csv) · [Independent audit](metrics/tile_audits.csv) · [Individual rows](metrics/tile_rows.csv).

In the first full-window QUIETINK test the controller completed 16 of 16 ordinary two-colour paintings and withheld on 16 of 16 protected histories with 3,348 delivered characters. It measured the correct marked area throughout all 43,200 drawing-window ticks. It proposed 6,801 button-active ticks. All reached the simulated app, zero on a protected trial, none unverified. See [the visit rows](metrics/room_panels.csv) and [individual events](metrics/room_events.csv). The `narrow` control supplies a crop. The `beyond` arm starts outside the graphic. For `twins` and `missing`, withholding on *every* request is required. The ordinary completion counter still records unsuccessful positive tasks in those arms.

## Additional commands

The 19 earlier modes are `$modes` in the preceding block. Use unique names on reruns.

```powershell
$smooth='smooth125','smooth150','duplicate_smooth125','duplicate_smooth150'
$old='bicubic125','bicubic150'
$all=$modes+$smooth
$compare=$old+$smooth
foreach ($i in 1,2,3) {
    $opt="v2kernel$i/u000600.pt"
    & $py -I -B -u fit_kernel.py --checkpoint "v2phrase$i/u000600.pt" --name "v2kernel$i"
    & $py -I -B -u kernel_probe.py --checkpoint $opt --name "v2kernelprobe$i"
    & $py -I -B -u pane_trial.py --checkpoint "v2phrase$i/u000600.pt" --split check --tests $compare --name "v2panephrase${i}checkfilter"
    & $py -I -B -u pane_trial.py --checkpoint $opt --split check --tests $all --name "v2panekernel${i}checkfull"
    & $py -I -B -u tile_audit.py --previous "v2proofread${i}check" --name "v2tileproof$i"
    foreach ($arm in 'main','beyond','twins','missing') {
        & $py -I -B -u room_test.py --checkpoint "v2quietink$i/u000600.pt" --mode $arm --split check --name "v2towerquietink${i}check$arm"
    }
}
& $py -I -B -u tile_audit.py --previous v2proofread2check --tests learn --name v2tileproof2first
```

## Retest with the calibrated space contact

The same held layouts at native resolution on the larger screen now have [complete measurements](metrics/room_panels.csv) for all three QUIETINK fits. All saw the intended panel on all 43,200 graphical ticks. Each typed 3,348 characters, completed 16/16 approvals and abstained on all eight refusals and eight uncertain requests. The raw and applied active button counts matched at 6,801, 7,057 and 6,638 respectively. There was no early press, veto, focus error or held button after the visit. The eight layouts recur across conditions and seeds. The title pattern and simulated foreground switches remain supplied conventions.
