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
