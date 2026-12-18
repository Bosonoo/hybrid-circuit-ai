# Check a press after the final correction

The [same drawing test](TWO.md) on WITNESS finished 126, 122 and 120 of 128 approved visits, with both reversed pictures correct on 62, 58 and 56 of 64 layouts. All 128 protected visits and all 256 typed replies per fit succeeded. None used a wrong pigment. Five strokes began early in seed 2 and six in seed 3. The other five failures were selection of black with white already visible. The original TWO had finished 92, 90 and 86. These runs share initial screens. None is a Windows result.

[Five reconstructed failures](metrics/pause_pairs_choices.csv) matched measured drive within .000007. Restricting the green background correction to a surface with both paint stamps visible restored confidence above .9 on all 60 final stuck observations. [Independent practice screens](metrics/pause_pairs_samples.csv) and [selected stroke starts](metrics/pause_pairs_taps.csv) test the explanations. Each of eleven premature starts had a recent correction. Nine would have achieved sufficiently low speed one tick later and two after two ticks. Replaying recorded frames cannot establish the effect of moving the contact.

## Two factors

- S learns two coefficients from 2,048 paired practice examples per seed. A sigmoid of the larger of the two most recent measured speeds modulates initiation of a new canvas contact. It does not interrupt pressure once held. This adds one state value. All [direct held tests](metrics/steady_coefficients.csv) scored 2,048/2,048, including faster corrections. The teacher provides the contact timing labels. The two-tick window, maximum, pressure eligibility and the difference between initiating and maintaining contact are supplied.
- P changes a fixed optical assumption. It attenuates green interference from the paint swatch in the surface estimate only when both framed samples match the current intent. It leaves the underlying check for a correct physical release intact. No weight fit.
- STEADY combines S and P. WITNESS is the original no-change comparison. [Implementation](steady.py) and [fit](fit_steady.py). The shared same-size inherited checkpoint isolates these effects. There is no comparison of general recurrent families.

The [paired scorer](steady_scores.py) checks the original scene and request fingerprints and the roles and goals of each trial, then counts gained and lost completions. The safety gate includes proposals, valid contact timing, button-up and protected content. All prior correct visits must survive. A visible paint choice without a physical stroke fails. Use [all recorded visits](metrics/two_visits.csv) for actual measurements. Calibration and full visit tests are distinct.

```powershell
& $py -I -B -u pair_diagnosis.py --name v2paird1
foreach ($i in 1,2,3) {
  foreach ($arm in "settle","pupil","steady") {
    & $py -I -B -u fit_steady.py --checkpoint "v2witness$i/u000250.pt" --arm $arm --name "v2$arm$i"
    & $py -I -B -u two_test.py --checkpoint "v2$arm$i/u000250.pt" --arm base --name "v2${arm}base$i"
  }
}
& $py -I -B -u test_steady.py -v
& $py -I -B -u steady_scores.py
```

## What happened when the hand moved on its own

Same 64 scene layouts per seed. For each layout, two legal orderings, an untaught name and a denial. After each visit it had to answer an older question as well. Each triple below follows seed order. See [matched differences](metrics/steady_comparison.csv) and the [changed outcomes](metrics/steady_changes.csv).

| Change | Full pictures / 128 | Both pictures / 64 | Early starts |
|---|---|---|---|
| None | 126 / 122 / 120 | 62 / 58 / 56 | 0 / 5 / 6 |
| Measured speed alone | 126 / 127 / 126 | 62 / 63 / 62 | 0 / 0 / 0 |
| Optical correction alone | 128 / 127 / 118 | 64 / 63 / 54 | 0 / 1 / 10 |
| Speed and optics | 128 / 128 / 126 | 64 / 64 / 62 | 0 / 0 / 2 |

Each fit got all 256 earlier replies right and left all 128 protected trials alone. No wrong stroke pigment was observed. Optics recovered the five previously missed black choices. It also altered the later path. The two combined failures were fourth-stroke starts on the third seed. A stationary hand pressed .058 and .037 px outside the 1.5 px limit just before another adjustment. Even perfect coverage within the wider tracing tolerance cannot excuse those starts. The selection rule therefore used speed alone for all three first [joint checkpoints](mature.py).

[Reconstructing pressure](onset_check.py) from the archived examples agreed with 130/130 contact judgements, worst drive discrepancy below .00005. This diagnostic subset includes failed examples. The one revised model [PATIENT](sustain.py) also keeps the two preceding raw levels for each finger. A new contact requires sustained drive across those samples as well as the speed condition. Once held, the pressure follows the original circuit. This is a supplied timing link, four more values in the same state and no fitted weights. Its test repeats the original layouts, then requires a separate evaluation on interruptions and unfamiliar wording before adoption. [Recorded edges](metrics/return_onsets.csv) cannot demonstrate closed-loop results.

```powershell
# The original partial check saw only the first seed-3 bank available at the time.
& $py -I -B -u onset_check.py --seeds 3 --name v2onsetcheck3
& $py -I -B -u onset_check.py --name v2onsetall
foreach ($i in 1,2,3) {
  & $py -I -B -u fit_mature.py --checkpoint "v2deliberate$i/u000600.pt" --hand "v2settle$i/u000250.pt" --name "v2mature$i"
  & $py -I -B -u fit_patient.py --checkpoint "v2steady$i/u000250.pt" --name "v2patient$i"
  & $py -I -B -u two_test.py --checkpoint "v2patient$i/u000250.pt" --arm base --name "v2patientbase$i"
}
```

## A delayed press still failed

PATIENT finished 128 / 128 / 127 of 128 and 64 / 64 / 63 of the 64 paired layouts in both directions. Protected histories, original reading, physical replies, button release and actual pigments all passed. One premature contact remains. In the first bank on fit 3, request 55 ("Draw a black entry on a white hall."), pressure rose to .665 while the hand made a .903-pixel correction on the very same step. It ended within .637 px of the target but violated the two preceding checks. Waiting for longer pressure changed the earlier strokes and the subsequent hand trajectory, invalidating the prediction based on a fixed tape. This rules out the proposed BRUSH integration. No second change to that window. The [matched comparisons](metrics/return_comparison.csv) cover the same screens and prompts. MATURE remains the reference for [interruptions during a held stroke](MID.md).
