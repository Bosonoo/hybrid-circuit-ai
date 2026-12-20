# How much time does a correction need?

A second card can simply rearrange the pictures or exchange the meanings of two words. If the circuit is already close to the new associations, can it stop working earlier? This is a follow-up to [NICKNAME](NICKNAME.md) with new films, names and casts. Its narrow question is the time to stop a particular memory update. [The registration](LEDGER.md) predates the calibration. Neither the learned threshold nor the number of updates decides the answer.

### Method

Keep each frozen TABLEAUR paired reader, its hand, timed write and shared 6,144 values. The programmed residual update, letter segmentation and known visual locations are unchanged. The first card always gets four internal cycles. On each subsequent legend, take a step, calculate the largest of the three remaining error lengths and stop if that voltage is below or equal to a learned threshold. Limit the update to 16 cycles. This takes place on the same input before the next question. Only the completed result is committed. A cycle is arithmetic inside a tick. It does not wait for another camera sample.

Learn just one scalar per fit. The examiner sweeps 151 thresholds from 0 to 1.50 on 48 training continuations. Minimise wrong proposed answers plus 0.015 per cycle on each five-question continuation. Break a tie in favour of the smaller threshold. Proposals are graded from the responses the examiner wants. No intermediate target for how much time to take is available. The scalar and the fixed mechanism together choose the time. This is supervised calibration, with no additional neural weights or example bank.

[Practice](patience_world.py) excludes the new combination of shared first and last letters. Test that alongside the two earlier patterns. Each condition has twelve new films, six with placements that reverse the familiar roles. Each film has five initial replies and two continuations of five. They share a prefix. Credit is for 36 distinct histories and 540 physical answers per seed, of which 360 occur after a second card. Require the NICKNAME pass on every condition.

[The actual actor](patience_cell.py) receives RGB observations and drives three voltages into a simulated mouse. The comparisons stop at proposals. [After filming](patience_run.py), the examiner calculates all 16 hypothetical writing budgets from the same observations. In each version the question reader keeps evolving over the five replies. The grader checks that the selected budget agrees with the original proposed characters, including wrong ones. Every alternative sees the observed question crops. No hypothetical answer or future observation returns to the acting policy.

### First result

PD4 seed 1 fitted a threshold of 0.33. It passed **36/36 whole histories**. It correctly typed every answer and left the untargeted facts intact on this test. It needed 225 internal steps across 72 second cards, an average of 3.125. This excludes the initial card and the work of checking the residual.

| Proposals after a second card | Correct out of 360 |
|---|---:|
| Calibrated stop |360|
| Sixteen fixed steps |360|
| Four fixed steps, also the rounded-up budget |357|
| Mean of 71 nonidentity rotations of the same time allocation |302.62|

The behavioural pass and the efficiency comparison have different criteria. More than twelve extra answers over shuffled timing, within three of sixteen steps and no more than four cycles on average were met. The gain over the fixed rounded-up budget had to be at least four. It was **three**, so the joint test failed. These counts do not establish a latency advantage. The other seeds and GRU comparisons are separate decisions. The same fixed update is in both families.

### Replay

See [settings and thresholds](metrics/patience_fits.csv), [calibration](metrics/patience_calibration.csv), [grid](metrics/patience_grid.csv), [all budgets on the first seed](metrics/patience_fixed_1.csv), [rotations](metrics/patience_rotations.csv), [histories](metrics/patience_histories.csv), [per-condition scores](metrics/patience_panels.csv) and [decisions](metrics/patience_decisions.csv). Run in the V2 directory with the private artifacts from TABLEAUR and `$h` pointing to their private root.

```powershell
foreach ($i in 1..3) {
  foreach ($a in 'PD4','GP4') { & $py -I -B patience_run.py $h $a $i }
}
& $py -I -B patience_scores.py
& $py -B -m unittest test_patience
```

These are synthetic visual exercises. The page marker, crop arrangement, fixed three-letter answers, verification, retry and acknowledgement rules all matter. No full desktop or open-ended language score follows from this result.

### All six fits

The circuit and GRU each typed **540/540** answers on **36/36** histories per fit. The same 36 films are viewed by each fit. Each film contributes one prefix and two continuations. Six runs do not make six independent test sets. Only the calibrated condition performs physical typing in this study. The columns below score proposed answers on the second cards, out of 360.

| Reader and seed | Threshold | Cycles for 72 cards | Chosen | One step | Fixed four | Fixed sixteen | Shuffled mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| PD4 1 | .33 | 225 | 360 | 264 | 357 | 360 | 302.62 |
| PD4 2 | .33 | 230 | 360 | 264 | 359 | 360 | 302.04 |
| PD4 3 | .33 | 231 | 360 | 264 | 360 | 360 | 295.10 |
| GP4 1 | .33 | 225 | 360 | 264 | 358 | 360 | 302.42 |
| GP4 2 | .27 | 279 | 360 | 264 | 359 | 360 | 312.49 |
| GP4 3 | .33 | 231 | 360 | 264 | 360 | 360 | 295.10 |

All six passed the physical task and failed the joint timing decision. The training sweep makes a useful distinction between cards, as shown by transferring its allocation to the wrong cards. The stronger fixed comparator already scored 99.17–100%. None gained the required four answers. No retuning. The number of cycles is a count of updates, with neither the residual test nor the eye and hand charged. The experiment does not identify whether a learned mechanism could discover the rule for when or where to write.
