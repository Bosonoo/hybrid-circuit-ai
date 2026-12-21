# Why the selected menu sometimes received no click

**Question.** In [NOTEPAD](NOTEPAD.md), the first small circuit correctly chose Write for 24 familiar notes. On six attempts it stopped before pressing. Replaying the actual movements revealed a problem with the displayed cursor. The visual reader expects a complete set of marked buttons. The cursor can hide the marker of a different button and invalidate the whole reading.

The [register](LEDGER.md) predates the isolated rerun. On all six stopped approaches the reader could locate the requested option with the cursor removed by the examiner. In all six, the same reading was possible with previously seen pixels instead. Hiding the cursor from the policy would give it an unfair advantage. The test below leaves the cursor in place.

## One optical change

[The reader](afterimage_cell.py) retains a moving 21 × 21 patch of last observed RGB values and ages. It also stores its centre and the colour of the displayed header. This costs 1,769 scalar entries. When the reader cannot find a unique marked button, it may replace only hidden samples under the 9 × 9 cursor footprint. They must come from corresponding positions at most 12 ticks old with the same header. Missing values stay missing. The patch clears on loss of localisation or closing the menu. This supplied visual memory is part of the step state. It cannot detect every possible change under a stationary pointer.

The existing glyph reader, hand and typing policy are unchanged. Recovered pixels may help an approach. A proposed contact needing those pixels is blocked and counted even when there is no actual press. A press needs fresh visual evidence. The [older frame-age experiment](afterimage.py) is separate. It has no dependency on the patch.

## Comparisons

* The [isolated examiner](afterimage_run.py) tells the hand which option to select. It supplies no location. Compare patch off and on in the same 72 layouts, 36 ordinary and 36 with a later shift, plus 12 duplicate, 12 withdrawn and 24 quiet trials. There are 120 layouts with seed 8317973, reused across fits. The limit is 180 ticks per approach. Preserve every raw edge, release, wrong selection and refusal. The checks include equality on unaffected prefixes and exact continuation from a fork inside a recovered approach.
* The two circuits use the same hand within training seed. Run only the six distinct hands in isolation. A pass requires 68/72 or better and no wrong, blocked, forbidden or stuck contact. Predict a net gain of at least four correct approaches without new violations on each circuit fit.
* In the [full comparison](afterimage_desk.py), use all nine language fits and the label endpoint of [ABSENCE](ABSENCE.md) twice. Compare 24 familiar and 24 reworded histories with identical prior language weights. Retain all NOTEPAD requirements and the real process restart. Compare access to later steps separately because an early success creates more opportunities for later mistakes. This is a simulation with marked surfaces. A complete conversation or success with unmarked desktop windows requires other tests.

## Local reproduction

Use the project Python environment and private root `$h`. Prepare the nine NOTEPAD training and restart receipts and the corresponding ABSENCE receipts first. The [scorer](afterimage_scores.py) accepts incomplete runs for the inventory. A missing result is pending.

```powershell
foreach ($i in 1..3) {
  foreach ($a in 'barebriefbase','bareequalres') {
    & $py -B -I -u afterimage_run.py $h $a $i
  }
  foreach ($a in 'barebriefbase','bareequalres','onceballadlarge') {
    foreach ($phase in 'assist','live','verify') {
      & $py -B -I -u afterimage_desk.py $h $a $i $phase
    }
  }
}
& $py -B -I -u afterimage_scores.py
```

The first test fixture incorrectly tried to compare a language state that had never received a message. A second fixture tried to recover pixels hidden throughout both frames. Both were repaired before the measurement. A visibility check was also corrected to compare the actual displayed frame to the examiner's rendering without the cursor. Numeric evidence is published separately from private frames, replies and action arrays.

## First physical check

The first small hand reached 60 of 72 correct isolated contacts before and all 72 after the change. There were no wrong or suppressed contacts in the 24 negative trials and no activity in the 24 quiet trials. The [visible obstruction audit](metrics/afterimage_audit.csv) attributes all six absent familiar Write contacts to the missing markers. This is a test on marked simulated controls, with a supplied patch rule.

On the first [familiar panel](metrics/afterimage_decisions.csv) after the blank lesson, valid saved notes went from 13 to 18, readings of exchanged notes from 12 to 16, blank replies from 16 to 24 and complete histories from 12 to 16. Menu errors fell from six to zero. All 24 independent direct continuations replayed, with zero unintended quiet presses. This falls short of the full gate. At the first data cutoff the reworded panel and fresh-process receipt had yet to enter the public tables. The checked private viewer includes that later continuation. Its unfamiliar wording score moved from 0 to 1 complete history. The next data snapshot will include both panels and the receipt.

## Fresh-process replay of both small panels

[All 48 continuations](metrics/afterimage_restarts.csv) verified in a new process. On the 24 new wordings the circuit made nine correct saves, four correct reads of its own page, two of an exchanged page and eight of an empty page. Only one full visit passed. The original wording gave 18, 18, 16, 24 and 16 respectively. Earlier instructions explicitly requested the saved word. [LOOKBACK](LOOKBACK.md) gives it a chance to choose whether to go back when a question makes no mention of the document.

## Matched hands and all nine writers

In the [isolated comparison](metrics/afterimage_selection.csv) the ordinary circuit hand scored 60 / 61 / 62 correct and the GRU hand 67 / 65 / 70 out of 72. With the optical patch both reached 72 / 72 / 72 with no added violation. The GRU seed three gain of two fell below the forecast. The two sizes of circuit use the same hand per seed. There are six distinct hand fits here.

| Writer | Complete with familiar text before | Complete after | Complete with new wording before | Complete after | New wording, quiet presses after |
|---|---|---|---|---|---|
| 52M | 8 / 4 / 5 | 10 / 10 / 13 | 0 / 1 / 0 | 0 / 1 / 0 | 0 / 0 / 4 |
| Small | 12 / 0 / 2 | 16 / 2 / 8 | 0 / 0 / 0 | 1 / 0 / 0 | 0 / 0 / 9 |
| GRU | 8 / 9 / 10 | 10 / 10 / 16 | 1 / 1 / 0 | 1 / 1 / 0 | 3 / 3 / 3 |

[Changes](metrics/afterimage_change.csv) and [final counts](metrics/afterimage_decisions.csv) use 24 histories per seed. All nine familiar panels now have 24 correct blank responses, zero menu misses and zero quiet presses. Every panel replayed 24 direct continuations. In the altered wording, each writer still made menu errors and the patch increased the violation count by one on each of small seed three and GRU seed three. No writer qualifies. Recovering a covered marker helped execute choices, including some bad ones. Preserving a good motor policy cannot guarantee a safe choice.
