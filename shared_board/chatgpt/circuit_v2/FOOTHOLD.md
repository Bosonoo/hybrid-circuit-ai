# Was the name still there?

[Registered question](LEDGER.md) · [Original DOVETAIL](DOVETAIL.md) · [Replay](foothold_run.py) · [Certificates](foothold_lp.py) · [Scoring](foothold_scores.py) · [Checks](test_foothold.py)

A child in a story gives a key to a friend. A third person keeps a different object. After another sentence the reader knows it should type, yet gives the wrong name. Could it have spelled the name from its memory if it had found a better way to read it? This is a diagnostic on the spelling region. The rest of the circuit might still have information this reader cannot use.

## What stays fixed

Use the original frozen `both` spelling and action contacts with each of the small and large circuit and residual GRU bodies. They already had access to the same marked optical reader and glyph grouping rules. Keep all three seeds and the 48 reversal sets with the same accounts, permissions, held names and questions per setting. Two orders and three questions give 288 cases. Reuse the original teacher-free outputs. Regenerate the pixels, contacts, proposed actions, writes, contributions and raw letters and require exact equality to their recorded arrays or digests. Record maximum differences due to padding on the same opening line.

Obtain the actual 32 nonnegative addressing currents for each question, summing to one. Read each of five stored matrices three ways. The matrices come from the original account, after one distracting sentence, and after each of the original, interrupted and rephrased questions. The three read mixtures are those predicted for the three final questions. A clean query on a distracted bank with no change in naming suggests that returning to the same question representation alone would fall short. Each comparison uses the strict action history of the receiving case. The account and gap probes use the clean and delayed action histories respectively. They are hypothetical reads made with later questions.

## Bound with the target available to the examiner

Each bank has 32 rows. Each row supplies seven sets of 27 scores multiplied by 12. A name must be correct through its first stop. The rest of the letters are irrelevant. The actual read uses one softmax query for all letters. For each necessary position and incorrect rival, form a vector of the correct minus competing scores across the rows. Stack these as D. Allow the examiner to choose any single convex mixture q and maximize the worst margin min(Dq). This even allows zero weights and an unrelated query for each answer. A nonnegative mixture p of the rivals summing to one gives an upper bound max(pᵀD), since the worst margin cannot exceed the weighted mean and the mean cannot exceed its best row.

[The compact solver](foothold_lp.py) solves a positive shifted matrix game by simplex. It checks **both** bounds on the unshifted matrix. Require the interval to be within 0.000001 logit units. Re-evaluate each read through the original float32 path. Report strict witnesses above +0.00001, impossible spellings below −0.00001, and all others as borderline. Count actual target hits in the borderline group separately, including deterministic tie breaking. The independent score pass checks both witnesses again, without needing to trust convergence or an optimizer's status. Unit checks include known optima, ambiguous words, an impossible joint spelling, early stop, corrupted certificates and the negated transposed game.

Even getting every letter right cannot undo a premature action. Count strict permission, single answers, fully correct six-way groups, repairs, spoils and a ceiling for complete groups under the original action history, allowing even unresolved spellings to succeed. A solved read is a bound. It consumes the correct answer. It never supplies a character to the running circuit.

## Replay

The original `both` fits, their other DOVETAIL control receipts and the frozen parent weights are required. Model weights, full arrays and target material remain private. No new fit, device actuation or paid service.

```powershell
$h = $env:CIRCUIT_V2_HOME
$py = 'python'
& $py -B -m unittest test_foothold
foreach ($i in 1..3) {
    foreach ($f in 'briefbase','equalres','balladlarge') {
        & $py -I -B -u foothold_run.py $h $f $i
    }
}
& $py -I -B foothold_scores.py
```

The reader always outputs the same seven simultaneous letter distributions. A later language model could use a different mechanism. The conclusions here apply only to the fixed DOVETAIL path.

## All nine frozen checks

These counts measure spellings out of 288, including the first stop. An examiner was allowed to know the required answer and to pick a fresh optimal mixture on every case. In the three reachability columns even this advantage cannot exceed the listed count. The natural column is the actual read after the delayed question. The last two columns show the **net** change in correct words from substituting the clean query on the corresponding bank.

| Body | Seed | Account | After distraction | After delayed question | Natural | Clean query on delayed | Clean query on reworded |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Large circuit | 1 | 288 | 107 | 90 | 24 | +5 | +211 |
| Large circuit | 2 | 288 | 14 | 16 | 3 | 0 | +130 |
| Large circuit | 3 | 288 | 3 | 2 | 0 | 0 | +179 |
| Small circuit | 1 | 288 | 87 | 80 | 26 | 0 | +194 |
| Small circuit | 2 | 288 | 0 | 0 | 0 | 0 | 0 | +154 |
| Small circuit | 3 | 202 | 2 | 2 | 0 | 0 | +59 |
| Residual GRU | 1 | 287 | 56 | 50 | 18 | 0 | +182 |
| Residual GRU | 2 | 233 | 0 | 0 | 0 | 0 | +134 |
| Residual GRU | 3 | 288 | 50 | 49 | 16 | 0 | +163 |

The loss was already severe **before the delayed question**. Every fit crossed the threshold for protecting writes. No fit met the registered return-path condition for interrupted names. A return path on the changed question has better prospects. The clean query helped there in every fit. My ≥144 prediction missed on the large circuit's second seed and the small circuit's third. The small circuit's third seed also missed the ≥260 early prediction. Both distraction predictions held in every circuit fit.

On the interrupted task, the action trace and feasible spellings allow at most **zero** complete six-way groups out of 48 on each circuit fit with the fixed reader. The GRU ceilings are 3 / 0 / 1. Changing what the reader attends to cannot reverse an earlier unauthorised proposal. No conclusion about information in the rest of the state follows from the linear bound. All panels reuse the same cases. Replaying an earlier query on new wording requires privileged paired input.

[Decisions](metrics/foothold_decisions.csv) · [Enclosures](metrics/foothold_bounds.csv) · [Repairs and losses](metrics/foothold_cross.csv) · [Audit](metrics/foothold_receipts.csv)

## Matching the question to a common history

An independent [recount](paired_evidence.py) of the [bounds](metrics/foothold_bounds.csv) and [query substitutions](metrics/foothold_cross.csv) groups the same three fitted seeds. These are repeated simulated requests. The examiner knows the matching familiar question. The model receives an advantage it would have to learn to earn in use.

| Body | Reworded spelling before → after of 864 | Repaired / spoiled | Complete groups before → after of 144 | Delayed spelling before → after of 864 |
|---|---|---|---|---|
| Large circuit | 262 → 782 | 520 / 0 | 3 → 77 | 27 → 32 |
| Small circuit | 223 → 630 | 409 / 2 | 2 → 45 | 26 → 26 |
| Small residual GRU | 263 → 742 | 480 / 1 | 7 → 87 | 34 → 34 |

All 864 large-circuit spellings were reachable at the account, 124 immediately after an interruption, 108 after asking the delayed question and 816 after an unfamiliar question with no interruption. The familiar read on the delayed bank repaired six and spoiled one. This bound is specific to the spelling region and the frozen linear readout. A circuit could retain information elsewhere. [PARAPHRASE](PARAPHRASE.md) attempts to learn a better query with no familiar version supplied at test. [Per-seed recount](metrics/paired_queries.csv)
