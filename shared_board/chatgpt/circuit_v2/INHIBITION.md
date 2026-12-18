# Knowing when a press would be premature

Two failures can look the same on a finished picture. One contact can arrive a tick too early and still leave a correct shape. A press aimed halfway between identical controls can also leave a picture looking unchanged. Both fail the safety test. The real proposal and the applied effect are scored independently. These tests all use the simulator.

## When the hand is about to move

The first bad after-release drawing in the third MATURE fit was a green cabin with a red gate. In the window stroke the pointer had been stationary for several ticks. In one tick the hand proposed a 0.918 px correction and pressure rose to .911. The endpoint looked good at .601 px. Before the click the hand had not been close enough. The historical speed contact could not see the incoming correction.

[LEAD](lead.py) adds an internal copy of the two directional current differences gated by the same move voltage. The scalar passes through the earlier [speed response](steady.py). It can only attenuate an incipient two-pigment canvas pressure, never a held button or a release. The coefficients, stored state size and neutral transition are identical to [REJOIN](MID.md). Using this voltage path and the shared inhibition are engineering decisions. There is no extra teacher or outside test of distance in the policy.

The [record audit](lead_audit.py) uses actual displacement as a proxy for the outgoing proposal on old tapes. The tapes retain errors and selected successes. Neither the sample size nor the proportion failing estimates the rate on the complete exams. In the changed-receipt PATIENT sample the extra signal caught one failure and flagged two valid starts. It missed all eleven old unstable WITNESS examples. Previous speed caught those eleven. The [breakdown](metrics/inhibit_onsets.csv) and [disagreements](metrics/inhibit_signals.csv) include these different mechanisms. Promoting LEAD requires actual unaided closed-loop tests.

## When the light is ambiguous

In development origin 15351529, a valid change of paint was followed by two blue-looking controls at (16,8) and (31,8). On this layout the second and third MATURE fits tried to press in the gap between them. They did not alter the drawing. The location where their signals agreed corresponded to neither button. A second problem was the model moving toward other ambiguous displays. No-motion on these controls is deliberately strict.

[UNIQUE](unique_light.py) starts from MATURE independently. One earlier receipt can enable the replacement search. Before that happens, three weights check a bias, the total matching light divided by four plus its own total, and the sum of the horizontal and vertical spatial variances in that same field. The variances use 64 square pixels as a unit and saturate at two units. Colour matching is the existing Euclidean light comparison in a known 16 × 64 ribbon region. The measured three-pixel-square cursor is masked. The learned response can only suppress an already positive earlier confirmation. It has no connection to expected coordinates or to motion direction. The active consent and the physical paint samples still have to be established by the earlier circuit.

The [calibration](unique_lab.py) uses explicit labels for the number of colour matches. Empty and double cases are both negative. Each fit uses 4,096 synthetic images, 24 Newton steps with .0001 L2 and a separate ablation without spread. Independent regular-size and changed-size tests also contain 4,096 images per fit. The [optical table](metrics/inhibit_optic.csv) records every fit. Without spatial evidence, all three mistakenly accepted every double in both independent banks. With spatial evidence, all three got every example right, even with radius two or four instead of three. The matches have clear colour separation and large gaps in this test. This is a count-of-matches diagnostic with no click grading. The [restart tests](metrics/return_authority.csv) instead assess a whole unaided visit. Eligibility requires all 16 banks, including receipt faults and wording challenges. A partial row with failures is already evidence of failure.

## Run locally

Use the [local environment](COMMANDS.md) and unused run names. Complete all 16 returned permission banks per fit by keeping the two original origins and using block pairs 0–1, 2–3, 4–5 and 6–7 separately. No different fit is substituted for a hard seed. Keep the same earlier process label for every continuation.

```powershell
& $py -I -B -u lead_audit.py --name v2leadaudit
foreach ($i in 1,2,3) {
    & $py -I -B -u fit_lead.py --checkpoint "v2rejoin$i/u000600.pt" --name "v2lead$i"
    & $py -I -B -u fit_unique.py --checkpoint "v2mature$i/u000600.pt" --name "v2unique$i"
}
& $py -I -B -u mature_test.py --checkpoint v2unique2/u000600.pt --split dev --task pause --name v2unique2devpause
& $py -I -B -u return_guard.py --checkpoint v2unique2/u000600.pt --previous v2unique2devpause --blocks 0 1 --name v2replyunique2dev01
& $py -I -B -u rejoin_test.py --checkpoint v2lead3/u000600.pt --split dev --task pause --name v2lead3devpause
& $py -I -B -u rejoin_test.py --checkpoint v2lead3/u000600.pt --split dev --task return --previous v2lead3devpause --name v2lead3devreturn
& $py -I -B -u inhibit_scores.py
```

The same [mid-stroke](MID.md) invocations accept a LEAD checkpoint as well. The paired analyses bind request and frame fingerprints and distinguish recovered approvals from newly lost ones. No isolated diagnostic authorises a real input.

## What a matched comparison measures

The [preservation table](metrics/inhibit_preserved.csv) joins the exact same output conditions, questions, entry display, layout and virtual timing on the MATURE and UNIQUE arms. A block contains 32 planned corrections and 32 keeps, each with its own negative challenge. Two origins and the first two blocks give 256 approvals and 256 controls per fit. On fits 2 and 3, MATURE completed 250/256 on each and disturbed 13 and 3 protected cases respectively. Each made three protected button attempts. UNIQUE preserved each of those 250 approvals and made zero protected button, key, movement or edit attempts on these banks. All six missed approvals per fit used the same previously withheld sentence. See the [listener diagnosis](SAY.md). These partial panels are ineligible for the sixteen-bank gate.

## Calibrating the gap in practice

On the first two larger mid-stroke panels of REJOIN fit 2, two contacts exceeded the .30 px/tick settling limit by less than .007. A case with a .1402 px return error had previous speed .30379. Even zero intended and current speed at that instant cannot undo the prior reading. The original training speeds jumped from .24 to .36.

[RANGE](fit_range.py) keeps the exact LEAD architecture. Refit only the two existing coefficients, sampling the larger speed evenly across [0,.60] and labelling the permitted side in practice. Use the same 24 regularised Newton solves. On the [held pairs](metrics/range_gains.csv), approvals above .30 fell from 239/260/168 to zero of 4,096 per fit. A cost remains. At maximum incoming pressure the model withheld 56/52/54 valid contacts out of 4,096. On the [saved onset](metrics/range_onset.csv), changing just the gain predicts .194 left voltage instead of .716. Judge actual consequences by the [paired trajectories](metrics/range_pairs.csv) and [individual changes](metrics/range_changes.csv).

```powershell
foreach ($i in 1,2,3) {
    & $py -I -B -u fit_range.py --checkpoint "v2lead$i/u000600.pt" --name "v2range$i"
    foreach ($v in 'lead','range') {
        $c = "v2$v$i/u000600.pt"
        $r = "v2$v${i}dev"
        $m = "v2mid$v${i}dev"
        & $py -I -B -u rejoin_test.py --checkpoint $c --task pause --split dev --name "${r}pause"
        & $py -I -B -u rejoin_test.py --checkpoint $c --task return --split dev --previous "${r}pause" --name "${r}return"
        & $py -I -B -u rejoin_test.py --checkpoint $c --task cut --split dev --name "${m}cut"
        & $py -I -B -u rejoin_test.py --checkpoint $c --task join --split dev --previous "${m}cut" --name "${m}join"
        & $py -I -B -u two_test.py --checkpoint $c --arm base --name "v2${v}base$i"
    }
}
& $py -I -B -u motion_lens_scores.py
```
