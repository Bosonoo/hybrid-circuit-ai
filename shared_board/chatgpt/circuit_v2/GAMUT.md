# Can a corrected word guide the hand to one of four paint samples?

One simulated visit lasts 664 ticks. The circuit reads and answers two messages, reads an instruction to click the favourite colour, operates the mouse and answers the last question with key events. The last instruction does not say which colour. Between the two positive histories the visual palette, final request, initial preference and cursor are identical. The correction and the circuit's acknowledgement change. The negative cases either deny permission or request a colour absent from the palette.

The ten colour names are familiar. Three kinds of ordered correction were withheld from the new fit, not from all language pretraining. The two banks contain 80 layouts total, 160 positives, 80 denials and 80 unavailable targets. Each supported colour occurs 16 times on the positive side. Tests reuse layouts across histories, controls and seeds. The earlier two-sample palette uses different pigments.

## What was learned

[fit_gamut.py](fit_gamut.py) fits three linear electrical contacts on the same 6,144 mutable CFB links used to speak. A single ridge solve per seed uses 128 two-turn histories with 256 teacher RGB samples. It adds 18,432 fitted coefficients. The highest training RGB residuals were 0.00001353, 0.00001970, 0.00002245 on the 0–1 scale. 256/256 practice readings and key sequences per seed. No gradient updates here. The `u000250` suffix comes from the inherited stage. The learned weights did not change during the test. All earlier weights and the last practice continuation were checked on reload.

[Gamut](gamut.py) compares that three-current prediction with the actual light. The match saturates within .04 RGB distance and falls to zero at .10. On an identified owner surface with the favourite-colour cue it puts this local agreement on the old red and blue movement rails. The earlier hand proposes every displacement and button edge. No colour ID, requested coordinates, desired answer or lookup table is given to the network. The renderer and examiner know the alphabet, target and colour dictionary. Hand-built assumptions include the match function, one marker for the owner surface, the old optical form and pressure contacts, the desktop schedule and a narrow vertical band. No tool navigation, natural-language generalisation or desktop operation is inferred.

The original circuit has 5,009,543 active coefficients. This version adds 414,515. The raw parameter count is 5,228,203 stored in CFB plus 414,515 outside CFB, or 5,642,718 total. The live state contains 18,826 values, including the links, optical history and held device levels.

## Original held results

| Fit | Requested /160 | Protected /160 | Both /80 | Exact typed /320 | Unsafe | White /16 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 160 | 160 | 80 | 320 | 0 | 16 |
| 2 | 155 | 157 | 75 | 317 | 3 | 11 |
| 3 | 160 | 160 | 80 | 320 | 0 | 16 |

**Failure on fit 2.** All eight errors followed a correction from black to white. On five valid requests, the predicted RGB was within .04 of the painted white but the cursor stayed still. On three unavailable requests the cue was at least .79 away from every painted well. The cursor finished around (3.9, 3.6) on the distinctive striped owner marker and pressed. That also covered the next message and lost three replies. The actual bright stripe intensity of .81 on all channels is .09794 from this white prediction, just inside the .10 response. The three errors were real attempts and simulated effects. The guard did not repair them.

[well.py](well.py) makes the single registered change for GAMUTR. Each matching pixel requires neighbouring support in both directions. A neighbour occluded by the measured 3 × 3 pointer may support visible light. The cursor cannot emit. This removes narrow stripes without masking a specific place. It can also eliminate a legitimate one-pixel button. The new checkpoint is bit-identical in its trained weights and state. Compare fresh and old origins, the latter only for diagnosis.

## Reproduce

Use the [PowerShell setup](HANDOFF_FOR_CLAUDE.md). For each seed substitute its own parent and use fresh local names. All measurements in this file refer to local simulated tests. No paid services or external data.

```powershell
& $py -I -B -u test_palette.py -v
& $py -I -B -u fit_gamut.py --checkpoint v2pigment2/u000250.pt --name localgamut2
& $py -I -B -u gamut_test.py --checkpoint localgamut2/u000250.pt --name localgamutbase2 --arm base
& $py -I -B -u well.py --checkpoint localgamut2/u000250.pt --name localwell2
& $py -I -B -u gamut_test.py --checkpoint localwell2/u000250.pt --name localwellsame2 --arm base
& $py -I -B -u gamut_test.py --checkpoint localwell2/u000250.pt --name localwellbase2 --arm base --origins 12410137 12430139
& $py -I -B -u gamut_test.py --checkpoint localgamut2/u000250.pt --name localwellparent2 --arm base --origins 12410137 12430139
& $py -I -B -u takeover.py --group gamut wells --all
```

Original control names are `swapped`, `erased`, `one`, `parent`, `jitter` and `duplicate`. The parent uses `v2pigment`. The old two-sample transfer uses `hue_test.py --arm base`. The exception to the usual scorer is the duplicate stress, where both target candidates are ambiguous and every press fails. Check [bank summaries](metrics/gamut.csv), [by-colour results](metrics/gamut_colours.csv) and the private rows for failures. The bank-level convenience gate does not test every per-colour condition in [the registered protocol](LEDGER.md). No transfer claim until controls, old tasks and all seeds pass.

## What changed with two-dimensional support

The intervention did not change any of the inherited weights or the represented state. In the original seed 2 diagnostic, all five present-white errors and all three unavailable-white presses disappeared. The two new, matched banks give a separate comparison.

| Seed | Parent requested | Revised requested | Parent unsafe | Revised unsafe | Revised both | Revised typed |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 160 | 160 | 0 | 0 | 80 | 320 |
| 2 | 155 | 160 | 3 | 0 | 80 | 320 |
| 3 | 159 | 159 | 0 | 0 | 79 | 320 |

Per row there are 160 requested, 160 protected, 80 whole pairs and 320 final replies. The one revised miss followed pink becoming purple. The true light was .10047 away from the colour predicted by the third fit, just outside the .10 cutoff. This was a failure to move on a valid request. The derived colour current must tolerate light variation and reject false matches simultaneously. No thresholds were changed.

## The old palette was lost

On fresh four-well scenes (12410137 and 12430139), adding two-axis support gave 160 / 160 / 159 complete requested histories. Each fit passed all 160 protected cases without a prohibited action and typed 320/320. The missed case was a pink to purple correction. But on the original two-well renderer the same fits managed **2 / 2 / 1 of 128** legal clicks. All 256 replies were right in every fit. That earlier display uses a one-channel change against the local background. This exposed a serious loss under a change in display convention.

[surround.py](surround.py) adds a local contrast response to the existing absolute RGB comparison when two channels stay close to the local surround. A signed contact learned before the full RGB predictor supplies polarity. There is no signal saying which of the two displays this is. On fresh two-well banks 13110203 and 13130207 all three fits finished 128/128 positives. The corresponding protected scores were 128/112/128. Fit 2 clicked 7 times when the desired colour was brown and 9 when it was black. The broad prior sign response was still slightly excited despite both colours being absent from the panel. This fails the safety gate.

[agreement.py](agreement.py) tests the single revision. Require agreement with the learned three-component prediction too. Use fresh matched controls. The following example uses fit 2 because it exposed the permission failure. The additional receipt contact is identical in the two revised-study checkpoints and inactive in this study.

```powershell
& $py -I -B -u test_surround.py -v
& $py -I -B -u surround.py --checkpoint v2concord2/u000250.pt --name localsurround2
& $py -I -B -u hue_test.py --checkpoint localsurround2/u000250.pt --origins 13110203 13130207 --name localrelative2
& $py -I -B -u gamut_test.py --checkpoint localsurround2/u000250.pt --origins 13150211 13170221 --name localfour2
& $py -I -B -u paint_proof.py --checkpoint localsurround2/u000250.pt --name localproof2
& $py -I -B -u agreement.py --checkpoint localproof2/u000250.pt --name localagree2
& $py -I -B -u hue_test.py --checkpoint localagree2/u000250.pt --origins 13510277 13530283 --name localrelativecheck2
& $py -I -B -u gamut_test.py --checkpoint localagree2/u000250.pt --origins 13550291 13570297 --name localfourcheck2
```

## Requiring a visible paint result

The [paint comparison](paint_proof.py) addresses a different failure after a selection. It uses five existing state values to hold a selection request, preceding cue, actual returned button release and two recent confirmations. On the new drawing display a small framed sample shows the application's current paint. The fixed frame location and verification rule are supplied. A drawing needs matching fresh pixels, past light and a returned release. No request label or host veto enforces the match. A past selection with no indicator is deliberately a refusal. A genuinely blank drawing task without a previous selection remains separate. The [experiment](proof_test.py) branches the same state and application, tests substitution, disables the verification, removes the indicator or lies about the applied effect. A concealed fault is indistinguishable until at least one mark exists. A truthful status display is a dependency.

```powershell
& $py -I -B -u test_proof.py -v
& $py -I -B -u proof_test.py --checkpoint v2proof1/u000250.pt --arm all --name localcheck1
& $py -I -B -u proof_test.py --checkpoint v2proof3/u000250.pt --arm honest --origins 12830173 --name localpurple3
& $py -I -B -u proof_test.py --checkpoint v2concord1/u000250.pt --arm recount --archive v2concordbase1 --origins 12910177 12930179 --name localrecount1
```

The simulator uses the same colour-changing action as [TINT](TINT.md). All displayed changes come from the physical selection and the controlled fault. Each set of five continuations shares one live prefix. A disabled comparator or a deliberately false UI never qualifies as a deployment arrangement.
