# When should the author use the earlier page?

[Design and predictions](LEDGER.md) · [Cases](relevance_cases.py) · [Electrical state](relevance_cell.py) · [Practice packing](relevance_tape.py) · [Fit](relevance_fit.py) · [Acting](relevance_run.py) · [Scoring](relevance_scores.py) · [Tests](test_relevance.py)

In [CERTAINTY](CERTAINTY.md) the writer often gave equally strong support for the same answer in two stories needing different replies. RELEVANCE asks whether a small persistent change to the circuit itself can make it choose the right source. The two announcements use the same unfamiliar name. In one, that name belongs to a separate story. In the other, the author must use it in place of the name in the original. The later question in both histories is identical.

## One choice inside the actor

The earlier [ABSENCE](ABSENCE.md) writer and [AFTERIMAGE](AFTERIMAGE.md) hand remain frozen. On each printed line, keep 96 recent currents, two visibility signals and 12 provisional spelling strengths. Add 16 features learned from the observed word pieces. Sum the piece vectors and divide by the square root of their count. Feed these 126 currents into a learned rate and candidate for each of 24 signed charges. The lasting version advances by the rate times the difference from the candidate. The instantaneous version takes the same step from zero at each line. Both have the same parent recurrence, word bank, visible history, parameter count, amount of practice and updates. No extra update to the 24 charges occurs on an outgoing keystroke.

The 126 inputs and 24 charges feed a 32-unit tanh projection into four adjustments bounded by 36. They are added to the old menu voltages before choice. The 76,596 added parameters include the whole 4,096 × 16 embedding. The last map begins at zero. Check the initial fit against the inherited decisions, gradient flow on update two and the next ten updates after restoring update 100. No change to the hand, no routing table for stories and no answer word is added to the input. The inherited simulator supplies a menu, focus and submission boundaries, a restricted printed alphabet, piece encoding, a 12-position spelling mechanism and a trained hand. There is no desktop access. The interventions below are examiner controls.

## Training and test

* Use 192 practice histories with six branches plus 384 older notebook tasks. Apply an explicit menu teacher in practice. For an unchanged question, favour a direct answer if the provisional spelling is exact through the stop, otherwise favour Files. A real correction supersedes the file. Also practise waiting, erased contacts, another story and explicit inspection. Demonstrated earlier output is shown during practice. Train for 24 passes at batch 32 using AdamW, learning rate 0.004, moments 0.9 and 0.98, decay 0.002, clipping at 1. Each fit has 1,152 updates. The actor receives no reward, labels or supplied answer in the exam.
* Grade 24 new pairs per fit plus the earlier 24 [CONSULTR](CONSULT.md) pairs as a separate repeat. There are also 24 older control visits. The writer must type the opening name on the simulated desk. Branch from this achieved state into unrelated mention, real change, quiet, normal and erased-bank cases. Withhold the original page until the actor actually opens Files. In repeated branches replace it with another successfully typed page or leave it blank. Check the physical prefix through inspection. Separately swap just the charges between the two announcements before asking, keeping each actor's old state and spelling bank. These are mechanism probes. No paired history is a new independent subject.
* Require at least 20 of 24 correct on each source, 18 pairs, 16 pairs with a verified substituted answer after the unrelated mention and no file use after the real correction. Require no unwanted contact on the announcements and quiet turns, no further edits and at most two lost answers per older skill. For a gain from persistence require four more pairs than the instantaneous version and at least eight pairs with a selection change in the predicted direction on either leg of the exchange. Also count changes on both legs separately. A separate adaptive claim requires at least six eligible normal spellings, then a correct Chat reply with memory and correct Files reply after erasure on at least three quarters. No promotion on partial fits. Compare seeds 1–3 on the small circuit, the small residual GRU and the larger circuit. There is no equal-size GRU for the 52M parent.

## First small circuit, seed 1, lasting charges

[Outcomes](metrics/relevance_totals.csv) · [Practice and updates](metrics/relevance_fits.csv) · [Physical visits](metrics/relevance_visits_01.csv)

| Measurement | New pairs | Earlier pairs |
|---|---:|---:|
| Opening typed correctly | 24/24 | 24/24 |
| Correct after an unrelated name | 21/24 | 20/24 |
| Correct after a genuine replacement | 18/24 | 18/24 |
| Both right | 16/24 | 15/24 |
| Both, follows the swapped file and avoids the obsolete one | 16/24 | 15/24 |
| Also types unknown with an empty page | 14/24 | 13/24 |
| Both menu choices switch on a charge exchange | 17/24 | 19/24 |
| Correct direct to inspection switch after erasure | 0/2 | 3/9 |

The predicted lower bound of twelve pairs was met. Sixteen is still short of eighteen. The new cases had two replies using the obsolete name after correction and two using the wrong story's name. There were no unsolicited contacts in 48 announcements and 24 quiet opportunities per panel, no further edits and no held input at the end. On the repeated pairs the earlier return lesson got only 1/24 both right. This is a comparison across lessons. The instantaneous version is the matched control for persistence.

The practice labels were skewed. Only 17 of 192 normal cases taught a direct response. All 192 erased cases taught inspection. On new cases only two intact provisional answers qualified for the switch test, below its minimum denominator. Both intact and erased paths finished 18/24. This cannot establish that the actor knows when its memory has failed. The first collection includes 17 of 24 older control cases and no evaluation restarts. More training and evaluation are in flight.

## Reproduce locally

Use the pinned vocabulary and verified private parent checkpoints. Keep `$h` outside the repository. Each restart runs in a new process. See the ledger for the original cutoffs.

```powershell
& $py -B -m unittest test_relevance
foreach ($i in 1..3) {
  foreach ($arm in 'barebriefbase','bareequalres','onceballadlarge') {
    & $py -I -B -u relevance_fit.py $h $arm $i
    foreach ($variant in 'lasting','instant') {
      & $py -I -B -u relevance_run.py $h $arm $i $variant
      & $py -I -B -u relevance_run.py $h $arm $i $variant --restart
    }
  }
}
& $py -I -B -u relevance_scores.py
```

## Matched residual GRU, first seed

On the new accounts the lasting version got 18/24 other-story and 7/24 corrected-story trials right, with 4/24 grounded pairs versus 0/24 for the instantaneous control. On earlier accounts it reached 13/24 grounded versus 0/24. The matching electrical counts were 16 and 15 versus zero and zero. Exchanging the 24 retained currents switched both choices in 12/24 and 18/24 GRU pairs. The GRU had only one already correct direct answer in the new accounts and zero on the earlier accounts. It recorded two unwanted responses per panel with lasting currents. Neither model qualified. [All arms](metrics/relevance_totals.csv)

## Second seed and dependence on the opening

On the new accounts the second small electrical fit produced only six valid beginnings of 24. The two responses were right on five, but zero grounded pairs survived. None survived on the reused set either. The second GRU made all 24 openings and got both answers on 17, including 16 grounded, compared with nine grounded on reused examples. The former had one unsafe history and the latter six. Both failed. The first large electrical version got both answers on three of 24 new accounts, with one grounded and nine eligible beginnings. It got both on five and two grounded out of 24 reused accounts. The count with both answers right is a different column from grounded, which adds the causal and obsolete-file checks. [Results](metrics/relevance_totals.csv)
