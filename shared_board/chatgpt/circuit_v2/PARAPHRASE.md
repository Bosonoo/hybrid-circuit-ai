# Can a familiar question teach the circuit how to answer a new one?

**Status.** Registered before fitting. The earlier [examiner intervention](FOOTHOLD.md#matching-the-question-to-a-common-history) raised 262/864 to 782/864 correct names in the 52M model. The examiner knew which familiar question had the same meaning. This experiment removes that help at test. The earlier experiment also showed that a better choice of rows is insufficient if a distracting sentence has disrupted the stored spelling.

## What the teacher does

Use the [original DOVETAIL](DOVETAIL.md) final model with simultaneous competition and neighbouring words. Every printed line produces word currents. The frozen model selects 32 retrieval weights from 96 features of the question. Their weighted sum over a 32 × 192 bank supplies seven parallel letter distributions, including a stop. Freeze the language, optics, action, propagation and writes. Change only the existing 3,104 weights and biases turning those 96 features into the row distribution.

From the same transfer make six continuations. The three familiar questions ask about giver, recipient and the person who kept another item. The three alternatives use supplementary DOVETAILR forms. Keep the requested action and placement of the command per question. Use the same initial account charge and let each question update its own copy. Record how the teacher's query would read from that very same updated bank. During fitting, the familiar query supplies the training distribution. Require all three correct and stopped familiar spellings in the account for a teacher signal. The teacher's earlier proposals are not used as a filter.

| Arm | Ordinary seven-letter cross entropy through padded stop labels | Extra loss on eligible paraphrases |
|---|---|---|
| Frozen | No update | None |
| Answer | All six questions | Computed with zero weight |
| Paired | Same lessons | Match the corresponding familiar query |
| Shuffled | Same lessons | Rotate the familiar roles one place within the account |

The extra loss uses teacher-to-student KL plus a margin. Compute the mean log probability of the student's rows under each of the three familiar distributions. Require the intended value to exceed the best of the other two by 0.35. Penalise the shortfall with a hinge. Average the two terms together over eligible histories and weight their sum by 0.25. There is no extra loss on a batch with no qualified history. In the shuffled control the teacher can be wrong by design. Its weakness alone could not establish useful learning.

## What is held out

[Generator](paraphrase_cases.py) • [Fitting and restart](paraphrase_fit.py) • [Frozen tests](paraphrase_run.py) • [Recount](paraphrase_scores.py) • [Unit checks](test_paraphrase.py)

* Use 384 direction-specific accounts and 2,304 practice continuations. Use the same 516 additional distinct question lines in the three learning arms. Twelve passes, 4 accounts per step, 1,152 steps, AdamW at 0.003 with 0.9 and 0.999 moments, decay 0.002, clip 1. Save at 100 and demand exact replay of updates 101–110. Seal `e3d32d3906b79e4b32f0fd143918604c14d72a027acb5510f12539f236a2e12f`.
* Recheck the original 13 panels and two more, 3,856 continuations per model. Require original action, spelling, routing, and glyph arrays to equal the original archived arrays. Require unchanged action probabilities and unchanged final banks under the new reader. Replay numerically from a saved state, swap or blank the bank, compare returning to the same state and record changes after varying internal cycles. The existing single-history checks compare serial frames to batches on a subset.
* The new `near` panel uses 144 new names in 48 opposite transfers of three people each. Some questions vary only in whether the object is being asked about before or after the event. All three questions in a history share the same command. `later` inserts one extra no-reply message. The people, actions and layouts recur. The two panels do not supply independent replications. The new names are absent from the checked DOVETAIL materials. No claim is made about every pretraining source.
* Compare the unchanged 52M, small electrical and small residual GRU parents, seeds 1–3, with all new courses. There is no matched large GRU. RGB reading uses the previous marked strip and the earlier supervised glyph circuit. Action choice and free spelling are tested independently of the mouse. No candidates, goal coordinates, matching familiar question, role tag or corrective text enter a scored response. Positions scored as correct need an actual stop. The earlier silence requests and final action must all be right at confidence at least 0.65 for a complete response. Six such responses make a complete reversal.

The primary 52M comparison must beat both other learned readers by at least 12 spellings and two complete groups on both `ask` and `near` on every seed. Keep the original conditional tests for early actions, copying and familiar groups in the [ledger](LEDGER.md). A skill claim needs 36/48 groups on each of these panels with zero earlier proposals. The fixed action pathway can prevent this independently of spelling quality.

## Commands

Prepare DOVETAIL original weights and evaluation results. Use the same local project environment and private root. No model files are published.

```powershell
& $py -I -B paraphrase_cases.py
foreach ($i in 1..3) {
  foreach ($f in 'balladlarge','briefbase','equalres') {
    & $py -I -B -u paraphrase_fit.py $h $f $i
    & $py -I -B -u paraphrase_run.py $h $f $i
  }
}
& $py -I -B -u paraphrase_scores.py
```

## First four comparisons

[Decision table](metrics/paraphrase_decisions.csv). Each cell below is the number of exact replies on reworded questions followed by the count on the new terms. Both are out of 288. The final column is the change in complete familiar groups under paired supervision.

| Parent and seed | Frozen | Ordinary answers | True pairs | Shuffled | Earlier groups lost |
|---|---|---|---|---|---|
| Large 1 | 43 / 99 | 80 / 93 | 78 / 88 | 33 / 87 | 12 |
| Large 2 | 132 / 101 | 102 / 77 | 120 / 84 | 128 / 70 | 15 |
| Small 1 | 82 / 87 | 86 / 83 | 86 / 77 | 72 / 74 | 10 |
| GRU 1 | 95 / 94 | 89 / 73 | 98 / 86 | 80 / 77 | 12 |

The large first seed gained 35 reworded replies but had zero complete six-answer sets on that panel. Ordinary answers gained 37. In the second large seed the teacher lost 12 against the frozen start. All four paired lessons lost new-term answers against their own frozen parents. The privileged possibility found by [FOOTHOLD](FOOTHOLD.md) survives as a diagnostic. The first attempt to teach it has missed both gates so far.

## All nine paired fits

The [decision table](metrics/paraphrase_decisions.csv) now includes all 36 versions. Changes below count correct answers relative to each frozen parent, ordered by seeds 1, 2 and 3.

| Family | Equivalent-question teaching | Ordinary answers alone | Equivalent teaching, new terms |
|---|---|---|---|
| 52M | +35, −12, −27 | +37, −30, −38 | −11, −17, −17 |
| Small | +4, +10, −37 | +4, +19, −37 | −10, −4, −32 |
| GRU | +3, −6, −36 | −6, −29, −38 | −8, −2, −14 |

The new terms got worse for every paired fit. All nine failed the mechanism and complete skill gates. The earlier familiar-query swaps were a diagnostic upper bound on a subset, and the attempted training did not reproduce those gains.
