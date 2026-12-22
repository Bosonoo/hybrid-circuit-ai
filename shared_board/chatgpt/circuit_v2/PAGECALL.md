# Can a missing spelling make a second look worth its cost?

[Register](LEDGER.md) · [State](sourcebook_cell.py) · [Cases](pagecall_cases.py) · [Current](pagecall_cell.py) · [Counterfactuals](pagecall_exam.py) · [Run](pagecall_run.py) · [Test](test_pagecall.py) · [Recount](pagecall_scores.py)

The short answer is yes on a controlled loss of a word. Weak but correct answers triggered many unnecessary looks. A wrong answer with the usual strength was often left alone. The GRU and simpler approaches could also benefit. The learned joint rule failed its promotion gate.

## What the circuit gets to see

Use the six frozen [WIDECOURSE](WIDECOURSE.md) rich fits. A generated opening, followed by a real change or an unrealised suggestion. The visible page still has the original. Each of five questions begins with a copy of exactly that history. Letter contacts are a signed six-bit alphabet. A word occupies twelve positions including stop. The four value rows, source decision and shared evidence reader belong to the same numerical transition. The simulator supplies the words and the observed channel. It provides no intent, answer, name location or page contents to the decision. This experiment has no actual movement or free prose.

Only an internal answer can request an extra look. The prior explicit inspection and deferral decisions are left as they were. For practice, grade both outcomes once from the same history. Fit a linear current for the change in exact correctness minus a charge of 0.10 per additional inspection. 256 paired histories per seed, with intact or missing self spelling, internal answers only. Standardise features on these trials, ridge 1, unpenalised intercept. Positive current opens. At test the evaluator reads the counterfactual page after recording every vote.

* Energy uses mean absolute first-letter charge, its square, the lowest and highest absolute components. Four measurements plus intercept.
* Blind uses six source probabilities, their square sum and entropy. Joint adds energy and eight interactions of mean charge with those features. 21 coefficients with the intercept.
* Controls include no extra inspection, inspect for every internal answer, mean charge below 0.5, and the same joint fit with shuffled gains.

The examiner can remove or quarter the self spelling, preserving every prior read probability exactly. The opposing name intervention changes signs in the early deposit without changing a single absolute value then. Later interference can change absolute values. The cold test removes the opening's lexical cues as well. These interventions measure causal sensitivity to a known alteration. An unobserved natural memory failure could behave quite differently.

## Results

All six independent replays reproduced the fitted weights and exact decision masks. In the following table, the spelling deposit was deleted. Repairs and spoils count the opening and current questions out of 512. A diversion is a new voluntary visit on either of the two questions assigned to explicit display or outside handling. This includes cases already mishandled by the base reader. Pairs require all five questions right in both a suggested and a committed history. Every triple is seed 1/2/3. The 128 pairs within each panel are shared across actors.

|Panel|Repaired|Spoiled|Diverted|Complete pairs /128|
|---|---|---|---|---|
|Circuit familiar|384/383/384|0/0/0|0/0/0|128/127/128|
|Unfamiliar questions|384/383/384|0/0/1|2/0/0|18/96/36|
|TIMECOPY phrasing|384/384/384|1/0/0|145/144/0|55/24/57|
|Far|312/244/174|55/9/54|272/1/272|0/2/0|
|Extra|342/383/314|2/10/1|271/131/196|0/0/0|
|GRU familiar|384/384/384|0/0/0|0/0/0|128/128/128|
|Unfamiliar questions|319/384/383|18/0/1|74/56/63|28/54/54|
|TIMECOPY phrasing|384/384/384|0/0/0|73/143/0|55/24/30|
|Far|349/312/312|35/55/55|272/144/128|10/0/0|
|Extra|313/384/384|3/2/23|209/229/219|0/1/0|

On familiar language the simple half-strength rule gained 384/383/384 and 384/384/384, matching the combined method. With ordinary intact evidence the joint circuit still requested 20/69/66 unnecessary inspections. Quarter strength caused 360/354/361. With opposing signs the net gain was only 25/81/80, versus 384/383/384 on deletion. It can tell when the signal is weak much more readily than when it is misleading. Separately, the new wording exposed mistakes in deciding which question was being asked. On TIMECOPY the simple threshold matched the joint rule's net gains exactly in both families.

The [per-seed decisions](metrics/pagecall_decisions_01.csv) enforce ≥32 useful opportunities, at least 75% recovered, ≤10% needless looks, at most four spoils and five stale inspections after accepted changes on both intact and missing, net gain ≥40 and ≥24 over both blind and shuffled, exchange tracking on ≥75% of repairs, no explicit or outside diversion in any condition. Required across seeds on unfamiliar questions, TIMECOPY and another transfer panel. No setting qualified. Keep the cheaper test as a comparator. [PAPERKEY](PAPERKEY.md) examines the joint method on an actual writer and pointer.

## Reproduce

Use [the parent sequence](WIDECOURSE.md) first. Raw values, private contacts, progress and histories stay outside Git. Existing local CPU environment only. The fixture also uses the pre-existing tokenizer environment.

```powershell
& $py -I -B -u test_pagecall.py
foreach ($seed in 1,2,3) {
    foreach ($phase in 'first','restore') {
        foreach ($arm in 'rich','grurich') {
            & $cpuOnly -I -B -u pagecall_run.py $h $seed $arm $phase
            if ($LASTEXITCODE) { throw 'pagecall' }
        }
    }
}
& $cpuOnly -I -B -u pagecall_scores.py
```

[Calibration](metrics/pagecall_calibration_01.csv) gives exposure and fit hashes. [Summaries](metrics/pagecall_summary_01.csv) give all methods and interventions. [Masks](metrics/pagecall_masks_01.csv) are packed MSB first, 256 by 5, history then original, current, offered, displayed and outside. Adjacent rows have the same page and opposite decision. Use `pagecall_exam.unpack` and `analyse` to recover the counts. No trained tensor, transcript or screen is included.
