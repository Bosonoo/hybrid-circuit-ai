# Can two consistent observations protect a key assignment?

The [single-exposure tests](RELAY.md) showed a problem with trusting the whole alphabet. A keyboard that swaps just two visual effects can look familiar overall. Repeating lessons costs more actions, but gives the model evidence about individual effects.

## Mechanism and controls

The comparator is CHECKED, including its signed image comparison, whole-alphabet calibration, hand and veto measurements. The only experimental change is the rule for updating temporary key contacts. On each recognised key effect, [QUORUM](quorum.py) holds the previous two measurements on that key. A fresh measurement must agree with at least one before replacing the committed association. Squared distance ≤2.5e−9 in the existing eight-dimensional encoding counts as agreement. No button feedback, stale exposure or unrelated key may confirm a contact. The intent is to protect a previously used key while allowing a repeated, real correction.

The 1,520 added values are recurrent state. The hand still has to press each physical key. No new learned parameters, gradient steps, external alphabet lookup or correct answers in the transition. The role of each key, the feedback mark, fixed six-tick lesson, optical encoding, exact tolerance and two stored impressions per key are supplied assumptions. No claim of spontaneous learning of an arbitrary device layout. The experiment uses only the 128-square card simulator.

[The teaching decks](quorum_world.py) have four 95-key practice orders on each round. Each round changes the order and strength. A given round is identical across the two arms and paired interventions. The first clean and damaged histories share prefixes where appropriate. The 100 new test texts repeat across the interventions. Teacher actions and measurements are counted separately. A stale exposure does not count toward an agreement. Each branch continues the same circuit, cursor and key state across the classroom sheets. The test text forks do not change the state that encounters the next demonstration.

* On one bad teaching round, alternate the position of that round among first, second and last. Exchange a and b or rotate lower-case effects by nine. Three good lessons are a positive control.
* If two or three rounds repeat the same wrong result, agreement itself can support a wrong answer. Report those separately.
* Check one exposure, then disagreement, then a third fresh observation. Also replay the third round in a new process, checking ten individual steps, the physical lesson and the subsequent 100 strings.
* Present a different typeface after one initial lesson and separately after **two consistent** Courier lessons. The earlier association should persist after one conflicting observation and change after two consistent new ones.

The [registered criteria](LEDGER.md) include no wrong key proposals and at least 98/100 complete on each single-damage test. The intervention cannot make a consistently misleading keyboard truthful. This study measures short-term electrical retention. No personal weights or production input device are involved.

## Commands

Use the [local setup](COMMANDS.md), completed CHECKED measurements, and empty private output directories. Both methods see the same schedule and each generates its own action and effect stream.

```powershell
& $py -I -B test_quorum.py
foreach ($s in 3,1,2) {
    & $py -I -B -u quorum_test.py --checkpoint "v2checkedcard$s/u001000.pt" --device cuda --name "v2quorum$s"
    & $py -I -B -u quorum_test.py --checkpoint "v2quorum$s/u001000.pt" --previous "v2quorum$s" --device cuda --name "v2quorumagain$s"
}
& $py -I -B quorum_scores.py
```
