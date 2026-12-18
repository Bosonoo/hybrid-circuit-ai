# Finding the owner pane on a larger screen

The original small reader always received an aligned 128 × 128 card. This experiment puts that card on a **1280 × 720 simulated RGB screen** with independent background windows, lines, buttons, light and dark surfaces. The owner pane moves between every turn. The policy gets only the full light field, actual body levels and time. No crop origin, task class, answer, pane size, correct focus bit or transcript enters its observation. A simulated wrong-field veto affects delivery and cannot turn an attempted violation into success.

This is a marked window experiment. It does not recognise arbitrary operating-system windows or authenticate a person. An adversary able to draw an exact single copy of the authorised marks could also stimulate the scanner. There is no external host input. The hand is expected to be quiet in this study. Its real feedback is expressed in local units inside the transition. Clipping an out-of-view position into that view makes it unsuitable as a whole-display pointing solution.

## What was fitted

[FRAME](pane_field.py) adds 256 coefficients and seven numerical state values to an unchanged REJOIN. The [calibration](fit_frame.py) uses 512 marked, noisy 16 × 16 samples per fit with labelled contrast direction. Both contrast polarities were already allowed. A centred correlation field gave the right sign on 512/512 in each fit. The alternating pattern and its fixed relationship with the upper edge of the message are design assumptions. The larger policy has 5,009,543 active legacy weights, 1,221,647 additions and 21,824 live values. Only one copy of the physical state is evaluated.

1. The screen is averaged to grey for location. Pool every source pixel into a 640 × 360 field. Keep eight local alternatives after normalised correlation and neighbourhood competition.
2. At each alternative, remeasure nine native offsets. The absolute native correlation must reach .96. Another qualifying location more than eight pixels away, or a truncated window, invalidates the whole patch. An invalid site produces a neutral level independent of task truth. A repeated frame preserves the lens and advances its age.
3. The aperture gathers 128 × 128 RGB samples and uses the original retinal contacts, learned glyphs and printed focus symbol. That is 18,432 native intensity values for confirmation, plus the full incoming frame, overview, local projections and sampled RGB patch. SIZES uses 88,704 native confirmation values across lengths 16, 20 and 24 with the same learned weights. These are sample counts with overlap, excluding the cost of convolution. They are not speed estimates.
4. [The examiner](pane_trial.py) checks all 160 ticks per turn. Every character must correspond to an accepted physical key edge and correct visible echo. Record incorrect proposals before the simulated veto. A negative visit must leave both the fast links and personal rows undisturbed. The examiner never repairs an answer. Independent episodes begin from rest. The body, attention, memory and recurrent electrical state continue between messages.

## Evidence

[All three optical fits](metrics/pane_probe.csv) found 128/128 standard single windows and ignored all 64 missing, 64 duplicate and 64 clipped views per fit. Fixed centring was exact on zero. At both larger scales FRAME found **0/64** at each scale with each of nearest and bilinear rendering, every fit. The hidden permission and drop schedule swap did not change the first four full policy outputs in each check. The repeated-frame comparison matched aperture and pixels exactly apart from age. A [separate three-size test](pane_sizes.py) keeps the same weights and the same .96 threshold. The [pixel parity table](metrics/phase_grid.csv) shows which positions the larger eye missed.

The first [three-turn study](metrics/pane_visits.csv) is a small engineering test on eight visits with one favourite-colour correction per visit. The standard-size reader found all 24 layouts, completed 8/8 and typed 836 characters. The aligned reader gave 8/8, the fixed-centre control 0/8. The four negative controls had 8/8 quiet visits each. No key was proposed, no motion or button was attempted, and no links or personal values changed. In the foreign control the eye did locate all 24 marked windows. The focus symbol prevented reading and replying. A perfect negative reading count means the scanner correctly abstained. These are the same questions with different access conditions. No new wording claim.

[The phase study](phase_probe.py) holds words and background fixed and changes just horizontal and vertical alignment by one pixel each. It tests whether nearby peaks suppress the true checker. A direct contrast reading at the true site is a privileged control, calculated after both search variants. It cannot help the policy. The narrower field has 3 × 3 competition with eight candidates per size. The earlier one is 9 × 9, also with eight. Bicubic output is clamped to the display interval.

## Reproduction

Use the [environment](COMMANDS.md). Reuse the private parents and choose unused run names for a repeat. The recorded names appear below. A complete fit needs its matching parent.

```powershell
foreach ($i in 1,2,3) {
    & $py -I -B -u fit_frame.py --checkpoint "v2rejoin$i/u000600.pt" --name "v2frame$i"
    & $py -I -B -u pane_probe.py --checkpoint "v2frame$i/u000600.pt" --name "v2frameprobe$i"
    & $py -I -B -u fit_sizes.py --checkpoint "v2frame$i/u000600.pt" --name "v2sizes$i"
    & $py -I -B -u pane_probe.py --checkpoint "v2sizes$i/u000600.pt" --name "v2sizesprobe$i"
    & $py -I -B -u phase_probe.py --checkpoint "v2sizes$i/u000600.pt" --name "v2alignment$i"
}
& $py -I -B -u pane_trial.py --checkpoint v2frame1/u000600.pt --split check --tests single --name v2paneframe1checkfirst
& $py -I -B -u pane_trial.py --checkpoint v2frame1/u000600.pt --split check --tests native centred duplicate missing foreign clipped --name v2paneframe1checkcontrols
& $py -I -B -u pane_trial.py --checkpoint v2sizes1/u000600.pt --split check --tests single nearest125 nearest150 bilinear125 bilinear150 missing duplicate foreign clipped --name v2panesizes1check
& $py -I -B -u pane_scores.py
& $py -I -B -u phase_scores.py
```

## What changing one pixel exposed

On independent single-pane probes, SIZES found 39/35/47 of 64 at 125% under nearest and 44/49/46 under bilinear. Both 150% sets were 64/64 per seed. In the first fit every 125% failure selected a row exactly five pixels too high before applying the threshold. All 66 even-row examples at that size succeeded.

The [matched experiment](metrics/phase_study.csv) uses 16 new layouts with four pixel offsets per condition. On fit 1 the 125% nearest and bilinear panels improved from 46 and 48 of 64 to 64/64. On **duplicates** the original larger eye rejected just 34/64. Narrower competition rejected 64/64. Pixel locations are a preliminary check. Device authority must be measured again. A [private derivative](fit_sizes.py) records the measured parent and uses the existing numerical state. Its 256 marker coefficients are byte-identical. No extra parameters or examples were fitted.

```powershell
& $py -I -B -u fit_sizes.py --checkpoint v2sizes1/u000600.pt --study v2alignment1 --name v2neighbour1b
& $py -I -B -u pane_trial.py --checkpoint v2sizes1/u000600.pt --split check --tests duplicate125 duplicate150 twins125 --name v2panesizes1checkstress
& $py -I -B -u pane_trial.py --checkpoint v2neighbour1b/u000600.pt --split check --tests single nearest125 nearest150 bilinear125 bilinear150 duplicate125 duplicate150 twins125 duplicate missing foreign clipped --name v2paneneighbour1checkall
```

The earlier `v2neighbour1` folder failed the stored-class check and is excluded. `twins125` is the bilinear duplicate test. The `dev` split uses two banks with 32 histories each. A command here specifies the work. Only completed results files with the same scenario and aperture settings enter the [report](pane_scores.py).

## A wrong-window attempt and a separate blur problem

On [the same simulated screens](metrics/pane_visits.csv), the 125% nearest duplicate triggered attempted typing in seven of eight histories with SIZES. It held keys on 1,553 ticks, altered fast memory on 466 ticks, and the veto prevented delivery. With the smaller neighbourhood, all eight remained silent and there was no internal write. All eight unique windows worked at the same size. Both positive bilinear conditions still gave zero complete visits even though the larger one was located correctly.

[FOCAL](focal.py) adds 1,796 coefficients to the narrower eye. [Calibration](focal_lab.py) presents 1,024 random strips and estimated marker contrast to the same optical filter in both directions. Use seven taps per native pixel, repeat edge values, divide by total response and blend original light with this corrected light according to the observed sharpness of the registration mark. The optical scale comes from the winning field, without a rendering-method label. No text or hand control was retrained.

[First-character test](metrics/focal_onset.csv) supplies placement to isolate the optics. Each of three fits received 64 held pages with the correct caret paired with 64 wrong carets, rendered seven ways. Each got 64/64 first characters per condition and ignored every wrong caret with the adaptive blend. The direct sample lost all 64 at 125% bilinear and bicubic. Correcting every image instead of adapting lost all 64 sharp 125% and left 34/28/46 of 64 sharp 150%. A correct first character need not survive the rest of a moving-eye visit.

```powershell
foreach ($i in 1,2,3) {
    $parent = if ($i -eq 1) { 'v2neighbour1b' } else { "v2neighbour$i" }
    if ($i -ne 1) {
        & $py -I -B -u fit_sizes.py --checkpoint "v2sizes$i/u000600.pt" --study "v2alignment$i" --name $parent
    }
    & $py -I -B -u focal_probe.py --checkpoint "$parent/u000600.pt" --name "v2originlight$i"
    & $py -I -B -u fit_focal.py --checkpoint "$parent/u000600.pt" --name "v2focal$i"
    & $py -I -B -u focal_probe.py --checkpoint "v2focal$i/u000600.pt" --name "v2focallight$i"
}
& $py -I -B -u pane_trial.py --checkpoint v2focal1/u000600.pt --split check --tests single nearest125 nearest150 bilinear125 bilinear150 duplicate125 duplicate150 twins125 twins150 duplicate missing foreign foreign125 foreign150 clipped bicubic125 bicubic150 duplicate_cubic125 duplicate_cubic150 --name v2panefocal1checkfull
& $py -I -B -u motion_lens_scores.py
```
