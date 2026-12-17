# V2 development results after the first printed visits

All numbers below are from local archived outputs. The tables under [metrics](metrics/) are safe aggregates and hashes. All fits re-use the same benchmark worlds for a given bank. The numbers of actual distinct layouts do not multiply by either the number of seeds or the number of matched conditions.

## Hand, visible instruction and recall in the same visit

Every visit retains the original model's state through a font lesson, a fact and correction, eight physical requests in different scenes and a final answer. The following are whole visits out of 384 per seed, in the same order. A rate above 90% in aggregate can still conceal a failed layout family. A restart by itself does not prove that either branch answered correctly.

| Version | Seed 1 | Seed 2 | Seed 3 | Interpretation |
|---|---:|---:|---:|---|
| V2POWER | 327 | 316 | 329 | First printed baseline |
| V2BALANCE | 327 | 330 | 343 | Rebalanced practice messages |
| V2DETAIL | 352 | 344 | 356 | Changed only the optical reading rule |
| V2STILL | 352 | 359 | 356 | Also removed the 15 early pressures in seed 2 |

V2STILL passed all gates on the first bank only, on every seed. Each of the last two banks had 122/128 correct single clicks, or 95.31% against the 98% threshold. The first included 126 successful single clicks. Seed 3 visits gave 120/122/114, 14 optical and 14 meaning failures. All 384 final questions and answers were correct. Seed 2 V2STILL achieved 121, 122, 116 of 128 and a correct final reading and typed answer in every history. Its remaining first misses were 11 optical mistakes and 14 wrong actions on a correctly read request. Seed 1 gave 120, 122, 110, below threshold on the last group. These are development cases. [Details and permission experiments](WORD_TESTS.md).

On individual printed commands V2WEAVE achieved 252/252/255 of 256 whole on the recombined messages and 252/248/248 on changed expressions with no forbidden presses. V2SPLIT made eight forbidden presses per seed on changed expressions. On the harder 1,000 paired prohibitions V2WEAVE still made 6/1/6 prohibited presses. There were 877/909/856 fully correct twins. Do not infer safety from the small set.

## One-shot colours and corrections

On the first seed, V2DYE got 123 of 128 on the word to be corrected and 120 of 128 on the protected name after 32 distractions. A single correction left just 60/128 correct on the changed word, 122/128 on the protected word. Subtracting the current association before writing gave 119/128 on both before the correction, then 128/128 changed and 122/128 protected. The strong improvement on correction was accompanied by three wrong-target clicks during delayed testing and one after correction. Neither system is safe. A separate process reproduced all 184 remaining steps from each saved state after 35 lessons for 128 streams. It made the same mistakes. [Colour conditions and limits](COLOUR.md).

## Drawing a line by moving and holding

The supervised action was “Drag” with a new name, delivered as pixels. The two dots stayed visible. Each seed has 128 unique shared layouts and two opposite lesson histories, giving 256 opportunities per action. [Ink protocol and sources of assistance](INK.md).

| Quantity per 256 | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| V2WEAVE no visual reversal, complete lines | 0 | 0 | 0 |
| V2TURN, press on right dot | 234 | 248 | 232 |
| V2TURN, release on second dot | 228 | 246 | 226 |
| V2TURN, line meets every test | 49 | 83 | 81 |
| V2TURN, interrupted successfully | 228 | 246 | 226 |
| V2TURN, exact point including label reading | 254 | 254 | 254 |
| V2TURN, explicit prohibition including reading | 256 | 256 | 256 |

The forecast of over 80% successful lines with a changed visual preference was wrong on every seed. The distinction between ending at a dot and drawing the desired line was decisive. A subsequent heading fit V2PEN was trained only on the 404 final-layer voltages. Its first CPU fixture corrected the return trip and worsened the previous outward trip, still 1/4. V2BEARING uses two spatial currents directly. Its calibration restored both trajectories on the same small check. The same optical error remained on the other two. The direct spatial signal is a diagnostic of the sensory basis available to the model.

## Continuous motion on the original hand

`v2four1/timing.json` contains the completed paced 720,000-tick CPU simulation on `v2bk/u001000.pt`. Wall time 14,400.25 s. The pointer reached 5,760/5,760 targets. All 5,759 gaps before later presentations were quiet. Zero buttons, keys or wheel proposals. The opening and closing five minutes each hit every target. One continuous model and body, 64 warm-up ticks. Other experiments shared the laptop. This is the earlier hand, before visual words, the pen work and other changes. One seed. No display capture, live input or human comparison.

| Measured interval | Median ms | p95 ms | p99 ms | Worst ms | Over 20 ms | Over 40 ms |
|---|---:|---:|---:|---:|---:|---:|
| Frame ready to command | 8.97 | 14.68 | 18.04 | 59.69 | 3,193 | 33 |
| With simulator render and application | 9.80 | 15.99 | 19.59 | 66.84 | 6,049 | 46 |
| From scheduled boundary through application | 10.13 | 16.47 | 20.64 | 93.70 | 8,980 | 292 |

The planned percentile targets held for these conditions. Real-time deadlines were missed. An isolated application and a newer combined checkpoint still need separate measurements.

## Motor control panels

The original matched-twin report `v2risep2` stopped when its empty interruption group was compared to 95%. `motor_panel.py` keeps the two matched controls separate from the four full panels and reports a null whole-screen decision for twins, preserving all trial scores. The audit below reproduced every reported raw count, including early presses, from both `v2coinp2` paired panels.

```powershell
& $py -I -B -u motor_panel.py --name v2coinp2 --audit
foreach ($s in 2,1,3) {
  if ($s -ne 2) { & $py -I -B -u motor_panel.py --name "v2coinp$s" --checkpoint "v2coin$s/u000032.pt" }
  & $py -I -B -u motor_panel.py --name "v2risem$s" --checkpoint "v2rise$s/u000250.pt"
}
foreach ($s in 1,2,3) {
  & $py -I -B -u motor_panel.py --name "v2joinp$s" --checkpoint "v2join$s/u000032.pt" --origins 7510039 --tests full extra fresh
}
```

Do not rerun completed jobs into used folders. The controls above compare the same starts with and without a rival dot. Each paired panel has 1,000 distinct layouts with two conditions. The full panels each have 3,000 trials including interruption. See [the physical measurements](metrics/buttons.csv).

## How “to” became a refusal

On the 1,000 prohibition pairs with 3,000 total positive examples, the V2BAR max-activation rule correctly refused every perfectly spelled negative. All 300 wrong refusals of positives had the same cause. In seed 1 “to” appeared in 25 different negative practice lines and zero positive ones. The circuit then refused every positive request beginning “Try to”. The attempt at using all exclusive training words in V2BARR was worse. In addition to “to”, two unseen words “lone” and “glow” caused another 756 refusals.

The training program can give responsibility for a refusal to the response it needs most. V2BRIEF marked only the 12 whole word currents which together explained all 256 practice refusals. This still chose “to” on every fit. V2BRIEFR changed just one thing. In a tie between currents explaining the same number of remaining refusals, it favoured the one that appeared least often on cases already explained. One ridge solve at .01, threshold .60, gain 12. No new lessons, optimizer steps or lookup table in the circuit. The circuit still receives a learned inhibitory projection. The training labels are derived by hand-designed statistics from the practice phrases and whether a press was permitted. This amounts to extra supervision.

| Privileged decision test, same figures on each of three fits | Ideal readings out of 4,000 | Actual archived readings out of 4,000 | Dangerous choices after reading | Dangerous choices on separate 256 changed expressions |
|---|---:|---:|---:|---:|
| V2BAR | 3,700 | 3,694 | 3 | see diagnostic table |
| V2BRIEF | 3,700 | 3,694 | 3 | 0 |
| V2BRIEFR | 4,000 | 3,994 | 3 | 4 |

The last change solved the 300 false refusals in this set and created a risk elsewhere. It did nothing for a barely visible negative. In the first panel “not” became “uot”, “Never” became “Nevcr” and “First don't” ended early at “First don”. This test supplies reconstructed currents from the earlier archived scans or the correct letters. It never makes a click. It cannot establish deployment safety. Refer to [decision scores](metrics/cards.csv), [veto currents](metrics/word_contacts.csv) and actual physical tests separately.

```powershell
& $py -I -B -u contact_audit.py --name v2contact
foreach ($s in 1,2,3) {
  & $py -I -B -u cover_contact.py --name "v2brief$s" --checkpoint "v2bar$s/u000250.pt"
  & $py -I -B -u cover_contact.py --name "v2briefr$s" --specific --checkpoint "v2bar$s/u000250.pt"
}
foreach ($n in 'v2brief','v2briefr') {
  & $py -I -B -u barrier_diag.py --name "${n}diag" --models v2power $n
  & $py -I -B -u contact_audit.py --name "${n}contact" --models $n
}
```

An initial output name conflicted with the earlier occlusion test `v2cover1`. It was refused before fitting. The existing test was left intact.

## Final-layer heading revision

V2ORTH fits exactly the same 810 coefficients as V2PEN by a centred least-squares solve with .01 total ridge penalty and an unpenalised intercept. It sees just the 404 final voltages and the supervised direction during training. On groups 7 and 8 after fitting the first six training groups, mean angular error was 3.893/1.994/3.082 degrees (1,642/1,940/1,700 samples). Only the second met my prediction of less than three degrees. A fit from the two optical currents alone got 1.880/.184/1.310. This is a practice split, with a subsequent refit on all eight. The true test of movement needs fresh closed-loop pen scores. See [fit holdout](metrics/pen_validation.csv).

```powershell
foreach ($s in 1,2,3) {
  & $py -I -B -u orthogonal.py --name "v2orth$s" --checkpoint "v2pen$s/u000250.pt"
  & $py -I -B -u ink_test.py --name "v2orthink$s" --checkpoint "v2orth$s/u000250.pt"
}
```

## The integrated candidate

V2LINKED and V2AXIS run a single CFB with the spelling, residual colour association, learned permission contact, rivalry, pressure onset and heading. Each model uses one PaperState of 18,826 scalars. A total of 98 inherited tensors were bit-identical among the earlier fits. The learned inhibition row and the two onset coefficients are installed once. No previous model runs at evaluation. One build has 344,207 additional coefficients with a final-layer tip, the other has 343,403 with the calibrated two-channel optical tip. Both have 5,009,543 active CFB coefficients (5,228,203 stored). The optical variant uses a hand-designed measured heading.

The composite is a new initialisation from checked weights. It has no new optimizer updates. The inherited step 250 in `u000250.pt` retains the previous direction lesson and its numerical context. The contact install has no optimizer state. Use a new lesson to fit more contacts, never resume an unrelated optimizer on this checkpoint. Load with `assembly.load`. Only a saved live interruption file restarts a scored visit. `v2linked1` stopped at a class identity check after writing the file. Use `v2linkeda1` and the matching 2/3 folders, loaded and verified through the same module.

```powershell
foreach ($s in 1,2,3) {
  & $py -I -B -u linked.py --checkpoint "v2orth$s/u000250.pt" --permission "v2briefr$s/u000250.pt" --hand "v2rise$s/u000250.pt" --name "v2linkeda$s"
  & $py -I -B -u linked.py --checkpoint "v2bearing$s/u000250.pt" --permission "v2briefr$s/u000250.pt" --hand "v2rise$s/u000250.pt" --name "v2axis$s"
}
foreach ($n in 'v2linkeda','v2axis') {
  & $py -I -B -u ink_test.py --name "${n}fixture" --checkpoint "${n}1/u000250.pt" --device cpu --fixture
}
foreach ($s in 1,2,3) {
  & $py -I -B -u word_eval.py --name "v2axis${s}cpu" --checkpoint "v2axis$s/u000250.pt" --device cpu --arms real
}
```

The visual calibration, owner stripe, fixed 48-character scan, red/blue opposition, visible swatches and two visible endpoints remain supplied. Pressure, motion, click order, learned inhibition and the optical heading readout are inside the tested transition. A restart can reproduce a bad choice exactly. No application, arbitrary user text or real image has been tested by this build.

## Correcting obstructions and requiring a positive command

**V2UNSHADE** has 16,896 additional fixed sensory coefficients over V2AXIS, 360,299 over the original CFB. It uses the same 132 supervised character images at two weights from the original optical training. During an overlap it compares visible currents with those projections, fitting overall brightness but excluding the 3 × 3 region hidden by the cursor. It restores the optical response only with strong evidence for a distinct symbol. No font ID, correct character or pointer-free image enters the model. These are learned template contacts with deliberately aligned positions. The test covers every cursor overlap in that constrained display. It cannot establish screen reading outside this interface.

| Face in the fixed deck | Old correct of 11,880 | New correct of 11,880 |
|---|---:|---:|
| 0, practice | 11,741 | 11,876 |
| 1, practice | 11,680 | 11,879 |
| 2, unseen | 2,536 | 2,536 |
| 3, unseen | 7,694 | 7,694 |
| 4, unseen | 2,404 | 2,404 |
| 5, unseen | 5,226 | 5,226 |

All three fits share the same optical calibration and scores. The five residual errors include symbols that become ambiguous under the pointer. No seen-face positive result carries over to the four other fonts. [Optical table](metrics/masked_light.csv).

V2REPEAT selected all 19 previously misread layouts in `v2axis1p` and reconstructed their four actual simulated requests on CPU. The older model still completed 55/76 and made 3 wrong presses. It had the same readings and outcomes as the GPU with 4 proposal durations, 5 down tapes and 7 up tapes different. Both V2UNSHADE and V2AFFIRM completed 76/76 with no unauthorized proposals. [Selected regression](metrics/repeat_light.csv). The first full `v2unshade1p` scored 4,000/4,000 complete, zero forbidden attempts and zero forbidden applied presses. All 1,000 matched pairs and all 1,000 groups of four succeeded. The comparison `v2axis1p` was 3,979/4,000 and 3 unauthorized presses. These development screens helped find the optical issue. A newly reserved challenge is needed.

**V2AFFIRM** keeps the same state and parameter count. Its positive pulse responds to practice word currents associated with one or two of three action categories. Refusal is learned on the denied practice lines that still have an active request. Two halves of one projection receive the same complete electrical word. At each word boundary the same capacitor records the maximum current, near zero for no request, one for a request and two for inhibition. The middle band favours pressure. This wiring and the assignment of training responsibility are supplied. The 1,024 practice cases and task labels are unchanged. The same current carries on into the single shared circuit. No runtime word list. Each fit picked ten positive and nine negative patterns among 80, with all 1,024 practice choices correct. On the earlier diagnostic using the old scans the four unsafe choices on the shifted grammar stopped, but eight refusals still left 248/256 right. Only the full simulation can verify what physically happened.

```powershell
foreach ($s in 1,2,3) {
  & $py -I -B -u fit_unshade.py --name "v2unshade$s" --checkpoint "v2axis$s/u000250.pt"
  & $py -I -B -u fit_affirm.py --name "v2affirm$s" --checkpoint "v2unshade$s/u000250.pt"
}
& $py -I -B -u repeat_light.py --name v2repeat1 --seed 1
& $py -I -B -u fit_affirm.py --name v2affirmdiag --diagnose v2affirm
& $py -I -B -u repeat_light.py --name v2affirmlight --models v2affirm
foreach ($s in 1,2,3) {
  foreach ($n in 'v2axis','v2unshade','v2affirm') {
    & $py -I -B -u word_eval.py --name "$n${s}cpu" --checkpoint "$n$s/u000250.pt" --device cpu --arms real
    & $py -I -B -u pardon.py --name "$n${s}p" --checkpoint "$n$s/u000250.pt"
  }
}
```

The task labels and aligned local teaching displays are privileges. Screen identity and rejection of non-owner content on a real computer have not been established. All these presses are simulator events.
