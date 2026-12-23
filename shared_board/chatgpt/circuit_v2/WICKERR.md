# Does a different sentence need a different way of listening?

[WICKER](WICKER.md) and [WILLOW](WILLOW.md) supplied the failure and a diagnosis. Change one sentence about what still works and the model frequently chooses the wrong tool. An examiner supplying the earlier inquiry repaired most failures. WICKERR asks whether the same circuit can learn to do this unaided.

## One revision with two independent factors

* **Course**. Fixed uses the original sequence. Varied replaces the working and broken sentences in eight of the sixteen messages per update. The identity of the world, four permutations, labels, question and order are exactly matched. It changes the number of words. The generator verifies the old sequence before varying the sentences. Use the [cases](wickerr_cases.py) for the complete practice and holdout definitions.
* **Inquiry**. The new [window](wickerr_cell.py) keeps the encoding of the proposed word, replacing the three following word positions with per-feature minimum, mean and maximum. This has the same number of learned parameters and the same lag. Its arithmetic changes. It loses the exact order of the three neighbouring words.
* **Comparisons**. Compare linked with pooled activity in each of the four combinations. Run the original GRU on each of the two courses. Reuse three original WICKER fits per seed, check those files and every original output, including the numerical discrepancy and the winning and second choices. Seven new fits per seed. No testing on a hand-picked epoch. The primary arm is varied window. Each arm starts from the same seed as before. A GRU still has substantially less internal state.

Each of the 24 worlds has four assignments. Ask for a story, job, tool and signal on different branches. This study classifies all three attributes at every request. It never writes the story. Only a separate [writer test](RATTAN.md) can establish whether any of this helps the writing. The signal is determined by the working tool. Teaching the job, tool and signal is extra training supervision. The four-letter-trace sensor reads a word through the boundary. The triplet of delayed positions is flushed at the end of a post. There is no fact transferred between different posts. This is a component experiment.

The earlier five panels are unchanged. Add four fresh qualifications such as “indeed works” or “fully ready”, with familiar introductions and assignments. Stress separately with negations and reversed statements of ownership. Keep the previous 80/96 all-answers, 38/48 opposite-owner professions, 16/24 full groups, 12-pair gain over pooled and 35 donor pairs with correct item. Reject a lost previously successful job-and-item pair under the owner intervention. The GRU comparison needs five more groups on every changed non-stress panel. To credit changing only the inquiry, require a further ten worlds over varied practice alone on both novel and qualifier, with at most three lost on common. To credit varying practice, make the same comparison with the fixed-course window. Do not infer a gain from a pooled average across seeds or panels. Use the timed [registration](LEDGER.md).

## Reproduce

Run [WICKER](WICKER.md) first. For every seed 1, 2 and 3 in its own local data area under the same private archive root, run each phase in a fresh process. Example for the Python environment in that study, with the archive in `CIRCUIT_V2_HOME`.

```powershell
foreach ($phase in 'check','pre','fit','exam','replay') {
    python -I -B wickerr_run.py $env:CIRCUIT_V2_HOME 1 $phase
    if ($LASTEXITCODE) { throw $phase }
}
python -I -B wickerr_scores.py
python -I -B test_wickerr_public.py --public
```

The [runner](wickerr_run.py) inherits the original restart, leakage and step checks. The [public test](test_wickerr_public.py) requires no training archive. Each `wickerr_receipts` row stores sixteen triplets separated by dots. Letters a to l index the twelve practice classes, in job, item and signal order. The 48 binary tie flags after the b prefix are in the same order. Ties count as errors. The [recount](wickerr_totals.py) regenerates the true assignments, the intended donor for each exchange, the ordinary, role and swap results and every gate. Full scores, second choices and private proof paths are excluded. Hashes cover all examiner records. Mark missing panels as pending until the reverse-order replay is present.

## First run

The first seed, subject to full public recount, produced 87/96 on common, 67/96 novel, 6/96 far, 33/96 gaps, 6/96 reversed, 88/96 qualifier and 48/96 negated. On the novel set the old link with varied practice alone managed 10, the fixed course with the new window 57 and the original 0. Far fell from 39 to 6. The corresponding common comparison lost three worlds versus practice alone and lost four previously correct pairs on an examiner swap. These are already enough misses to prevent promotion. The original expectation that changing practice would help more than the operator did not hold on the novel panel. The other seeds and full receipts are still in progress.
