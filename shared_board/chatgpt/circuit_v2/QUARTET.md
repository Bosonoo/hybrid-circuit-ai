# Which part of the memory did the interruption disturb?

[Design fixed before examination](LEDGER.md) · [Cases](sidetrack_cases.py) · [State substitutions and measures](quartet_measure.py) · [Free replies](quartet_run.py) · [Verification](quartet_scores.py)

The [first study](SIDETRACK.md) found the older trace of an answer disappears from the next output after an intervening message. Returning that trace alone still left the writer with no correct direct continuation after a separate story. This test asks what *other* information is necessary.

Use the first sixteen of the second set of 32 openings, with a pause, an unrelated story or a genuine new plan. Keep the same final question and the same random draw for every combination. The actor has made the first sentence itself. Cross four parts of the state immediately before the next question.

| Bit | If set, restore this from the end of the opening |
|---|---|
| 1 | The whole ordinary language body, including its native memory |
| 2 | The desktop region's spelling bank |
| 4 | The recent desktop currents used to interpret the next message |
| 8 | The eight competing strengths and index that enables their return |

The old read and speech are overwritten. Mask 0 is unchanged. Mask 8 has the same effect as maintaining the strengths through the interruption. Mask 15 has to recover the actual uninterrupted answer, even where it would now be wrong. Require exact agreement with SIDETRACK for each of those three endpoints, including answer, stop, states, voltages and random state. No optimisation. Splicing states is a diagnostic outside the deployed model. It cannot establish any new autonomous behaviour. In particular we do not give the answer to a model or drive an output device.

For each intervention, score the subject, subsequent action and complete sentence separately. An operational outcome requires a valid opening and waiting on the middle turn. The free direct forecast is scored even where the normal choice would be to look back. A selected direct answer also requires a Write proposal. Proposed use of Files does not supply a page in this study. Include failed starts in 16. Test sufficiency on the unrelated story at six net recoveries or more and within two of restoring everything. A factor is needed at full restoration if removing that factor costs at least four. Losing even one earlier correct change vetoes an unconditional fix. Average effects compare each factor on and off for all eight combinations of the other three.

## Commands

Use the setup and checkpoints of [SIDETRACK](SIDETRACK.md), without changing the order. Repeat for `barebriefbase` and `bareequalres` for seeds 1–3. Only the small circuit has the matched recurrent control. Commands run locally, in the same single-threaded environment. Keep the destination `v2quartet` plus body and seed under the private data root.

```powershell
$a = 'onceballadlarge'
$i = 1
& $py -B -I test_quartet.py
& $py -B -I -u quartet_run.py $h $a $i
& $py -B -I -u quartet_run.py $h $a $i --restart
& $py -B -I -u quartet_scores.py
```

Rerun all branches of both cases 0 and 11 in a fresh process. The scorer checks the numerical records for every case. Three toy checks cover source swaps, spelling versus object and direction of effects. In progress.

## 52M seed 1

All 16 histories were examined under each mask. 13 of 16 could actually proceed following the unrelated story. The original forecast missed the character every time among those 13. No one restored component fixed a complete continuation on its own. Holding the spelling bank, recent field and return together brought exact forecasts from 0 to 11 of 16, matching full restoration. Removing respectively the language body, bank, recent field and path from complete restoration cost 0, 11, 11 and 9 correct forecasts. The parallel pause comparison went from zero to ten with those same three preserved. The two exact replay cases matched.

Only seven of those 11 chose to write. Three chose Files and one waited. Two further Files choices did not have correct forecasts. Forward progress requires better selection as well as remembering. Blanket protection lost all eight correct change responses and proposed seven obsolete versions for writing. [HAVEN](HAVEN.md) tests permission at the point of replacement.
