# Should permission to write depend on the contents of a row?

[Registered criteria and time](LEDGER.md) · [Cases](steward_cases.py) · [Learning](steward_fit.py) · [Electrical update](steward_cell.py) · [Free answers](steward_run.py) · [Scoring](steward_scores.py)

[WHOLEWORD](WHOLEWORD.md) could retain every fresh word on one panel and still fail almost every correction group. [DILUTION](DILUTION.md) tests competition inside a sentence. This experiment separates the decision to change a row from the choice of words in that sentence. It starts with each frozen language model and its locally trained WHOLEWORD region. Only the latter and its new coefficients can learn here.

## A single change to the transition

If a row keeps fraction h of its old value and has an incoming increment d, a correction u changes the writing odds by a factor of a = exp(4 tanh(u/4)). Replace h by h / (h + a(1 − h)) and d by a d / (h + a(1 − h)). This maintains relative weights within the sentence. It reuses the same 6,144 bank entries. A learned projection combines the current line context, row key, d and a comparison value. Only the final 12-to-1 map starts at zero. Check exact initial identity, the first output gradient and the next upstream gradient.

* **Original** reads the previous local checkpoint with no additional lessons.
* **Plain** continues that region unchanged. It trains 37,393 coefficients.
* **Blind** and **Row** train 43,561 coefficients with identical initialisation. Blind gets the preceding row's incoming increment instead of an old value. Row receives its own previous contents. Both have 6,338 added state values including the bank. The 52M parent contributes 27,681 more.
* **Rotate** runs Row's learned parameters, rotating only the old values received by the permission calculation. The stored memories themselves, their addresses and the spelling query remain in their original order.

This is the [direct word interface](wholeword_cell.py), with word boundaries, a limited spelling alphabet and explicit routing supervision. It has one running state. No answer bank, transcript or reference query is available to the answering model. The offline teacher supplies text targets. There is no visible reading or physical execution in this experiment.

## Examples and decision

Use the prior language parents and their existing local fits for seeds 1–3. There are two circuit sizes and a small residual GRU. Architecture and prior study differ with size. No 52M matched GRU was available. Rehearse 384 earlier targeted examples and 384 earlier open or unrelated ones. Add 144 newly named plans with two styles, four opposite directions and two questions apiece. Shuffle all 3,072 once per epoch for eight epochs. Use AdamW with 24 examples, 1,024 updates, rate 0.001, moments 0.9 and 0.98, decay 0.002 and global clip 1. Replay updates 101–110 from 100. The three alternatives for a given parent receive exactly the same practice order.

Give each new plan an explicit update, a suggestion to discuss only, a removal and a statement of indifference. Probe both the target and an unrelated detail. Require a complete answer including the end signal. The last two have single-word reply conventions `none` and `any`. On the first two panels the alternatives are visible in balanced order. Then take them away. This last check tests whether a spelling mechanism that normally copies input can still answer.

Each panel has 24 groups of eight. The known and reworded panels have disjoint invented terms. The third reuses the reworded accounts. The original 72 delayed probes, 48 groups of four corrections and 48 unrelated controls return unchanged. Identical control outputs only establish retention of those particular outputs. The additional permission mechanism needs at least three more complete groups on rewording than both continuation controls and two more than Rotate. Check separate ceilings on false and lost updates, old losses and changed controls in the [registration](LEDGER.md). Skill requires at least 20/24 complete on each unfamiliar panel, no imagined edit accepted and at least 22/24 real updates per seed. A registration or a completed fit alone earns no credit.

## Replay

Use the existing local WHOLEWORD data and V2 environment. Course seed 9302401. Course receipt `648288fa9d14949f9b3999fb53346f223492a324dd3339f01f1541042d136baf`. Both the optimiser and a separate state continuation are replayed. The training and evaluation stages can reuse completed matching files.

```powershell
& $py -B -m unittest test_steward test_rails_scores
foreach ($i in 1..3) {
  foreach ($f in 'onceballadlarge','barebriefbase','bareequalres') {
    & $py -I -B -u steward_fit.py $h $f $i
    & $py -I -B -u steward_run.py $h $f $i generate
    & $py -I -B -u steward_run.py $h $f $i verify
  }
}
& $py -I -B -u steward_scores.py
```

## First two seeds

From [the decision table](metrics/steward_decisions.csv), the 52M parent went from 31 and 18 delayed replies right to 18 and 12 after row-dependent teaching. Ordinary continued practice scored 21 and 12, the blind control 19 and 12. None of the first two seeds for any body met the mechanism or complete skill criteria. The small circuit lost delayed answers too, 39 and 27 down to 12 and 11. Supplying a row's prior contents was insufficient to learn when an association ought to survive.

## Third large fit

[Delayed scores](metrics/steward_decisions.csv) in the third large fit went from 30 to 22 with the row update. Plain and blind practice both reached 25 and the rotated version reached 22. All three large fits regressed. This snapshot has 35 rows. The remaining comparisons are pending.
