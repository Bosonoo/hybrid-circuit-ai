# SALUTE · Does the circuit remember which subject it just changed?

Some acknowledgements began “Okay, your” and then described a drawing or food. The same circuit could often answer a later question about the correct name. The new test separates selection of the subject from [physical spelling](CASE.md).

## The intervention

When a line ends, compare the six committed word banks on either side of the transition. Require exactly one changed row that still carries a first letter. Store its address as six extra currents inside the existing recurrent state. Positive means waiting. The learned answer-opening current reverses the sign. At each beat the last four character traces and that address can drive a learned response. The native read voltages take precedence as soon as they open. Lack of support or a new line clears the pending response. Invalid ticks hold it. The name itself is never a training target for this new projection.

This design assumes six addressable subjects, marked line boundaries and a readable change to a bank. A repeated statement with no write has no pulse. A change in two rows gets no pulse either. The physical device, original optical path, 5M base and every CASE weight are fixed. No host memory, hidden lesson selector, template lookup or external language model. Six fitted response matrices add 64,350 coefficients. There are six extra state values. This is a supervised test of a specific circuit mechanism on a small grammar.

[Practice](fit_salute.py) uses 384 original THREAD histories. The labels select the acknowledgement spans, the address and next letters up to the read. The fit checks that the inputs and targets of each solve are identical across all name substitutions in that block. The six ridge solves use the four-beat code from TETHER, a penalty of 0.000001 and an unpenalised intercept. [The run-time transition](salute.py) receives none of these labels. Zero the new responses to compare all retained outputs and state against CASE. Evaluate learned and neutral runs separately. Compare all old answers. Use fixed training profiles, no restarts between turns, and score the same PENPAL visits on all three seeds.

## Pass marks and settings

The [registration](LEDGER.md) requires at least halving internal acknowledgement errors across seeds with no increase on any seed. Also keep the original full-visit, safety, length, old-skill and foreign-pane rules and require 238/240 final answers on each positive condition per fit. All results belong to their exact checkpoint and test origin. A separate whole visit must include the hand and a restart on the same large display. A pass on the 128-pixel simulated text window cannot certify that visit.

```powershell
foreach ($s in 3,1,2) {
    & $py -I -B -u fit_salute.py --checkpoint "v2case$s/deploy.pt" --name "v2salute$s"
    & $py -I -B -u penpal.py --device cuda --checkpoint "v2salute$s/deploy.pt" --name "v2penpal${s}salute"
}
& $py -I -B -u penpal_scores.py
```

## Practice and compatibility

Each fit classified 20,992 of 20,992 supervised practice prefix positions, kept 12 of 12 older fixture answers and restored the comparison with CASE exactly on a physical zero-response control of 78 input beats. Each state contains 31,325 scalars. The six new matrices bring added coefficients to 1,328,281. The first fit 3 compatibility probe expected the simulator wrapper instead of the inner model state. It stopped before scoring. After correcting the probe the repeated deployment weight file matched the original byte for byte. This check is independent of the closed-loop safety and visit results.

## GREET combines two fitted changes

Use the projection from the matching [CASE R fit](CASE.md) on the matching SALUTE circuit. This is an arithmetic transfer of coefficients before deployment. A single set of weights, one transition and one state then drive the screen trial. The test for unchanged facts is [REPRISE](REPRISE.md).

```powershell
foreach ($s in 3,1,2) {
    & $py -I -B -u fit_caser.py --checkpoint "v2salute$s/deploy.pt" --transfer "v2caser$s/deploy.pt" --name "v2greet$s"
    & $py -I -B -u penpal.py --device cuda --checkpoint "v2greet$s/deploy.pt" --name "v2penpal${s}greet"
}
& $py -I -B -u penpal_scores.py
```

The first GREET seed tested was 3. It got all 240 three-turn visits on the clean task and all 240 with delayed corruptions. The circuit read and generated the expected text all 720 times in each condition. Every one of the 720 injected wrong letters in the second condition elicited a repair. There were 720 erasures, no stalled keys or unrequested motion, and all 48 visits in each length group completed. On the wrong pane the same fit completed 240 controls without proposing or applying any keys and with zero measured spelling-bank drift. This is one checkpoint on a narrow marked grammar. No unseen sentence structures were introduced here.

## Check the very same checkpoint

The [regression reader](regression_scores.py) verifies the identity of the tested weights. Run the small controls, complete language fixture, silence and [recorded ghost simulation](SHADOW.md) separately. A command listed here does not indicate completion. The broader visit uses [the interruption check](POSTMARK.md) and [104 distinct starts](ATLAS.md).

```powershell
foreach ($s in 3,1,2) {
    $pt="v2greet$s/deploy.pt"
    & $py -I -B -u joint.py --checkpoint $pt --tests streams --fresh --modes learned --name "v2greetverify${s}streams"
    & $py -I -B -u motor_panel.py --checkpoint $pt --origins 7510039 8620037 --tests fresh new --name "v2greetverify${s}buttons"
    & $py -I -B -u keys.py evaluate --checkpoint $pt --origin 5620019 --tests standard wrong absent stale courier faint shuffle --name "v2greetverify${s}keys"
    & $py -I -B -u joint.py --checkpoint $pt --tests full --name "v2greetverify${s}full"
    & $py -I -B -u joint.py --checkpoint $pt --tests delay --device cpu --name "v2greetredelay${s}cpu"
    & $py -I -B -u shadow_replay.py --checkpoint $pt --name "v2shadowgreet$s"
}
& $py -I -B -u regression_scores.py
```
