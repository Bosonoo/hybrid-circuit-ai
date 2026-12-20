# Whose words displace a thought?

The circuit was told a character, a job and an object. The operator then supplied the same 68 pieces of a passage as a comment from the assistant or a new user message. The speaker signal controls writing. In particular, the 32-row rolling record accepts ordinary user contacts only. At the end of this user passage, none of the original 32 symbol contacts can remain. Their influence could still have reached other activity.

## Before the new mixed course

Correct free answers out of 72 in seed order. These are 36 cases with two question forms. Each intervention starts from exactly the same saved state as its counterpart. The no-passage column uses the immediate question. The last two columns use the user passage, then restore the earlier banks or put in a sibling's banks. The actual post-passage activity is retained.

| Model | Immediate | Assistant | User | Restore banks | Sibling banks |
|---|---|---|---|---|---|
| BRIEF 5M | 5, 7, 2 | 2, 5, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| EQUALRES GRU 5M | 3, 4, 4 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| BALLAD 52M | 18, 33, 28 | 12, 26, 32 | 1, 3, 8 | 7, 21, 28 | 0, 0, 1 |
| One read 52M | 21, 30, 27 | 17, 21, 33 | 0, 2, 7 | 11, 18, 32 | 0, 0, 2 |
| Four reads 52M | 20, 33, 26 | 16, 25, 32 | 0, 3, 7 | 11, 21, 32 | 0, 0, 1 |

For the one-read circuits, restoring just the 6,144 RIVET links gave 6, 10 and 27, compared with 1, 4 and 13 for just the rolling 32 rows. Four reads gave 7, 13 and 27 versus 2, 4 and 14. The earlier links deserve protection. The banks interact, so the changes cannot be added as independent contributions. BRIEF and EQUALRES have no such banks to substitute. Their last two conditions are identities by construction. The 5M comparison has matched shorter language practice. There is no 52M GRU here.

**Prediction wrong.** I expected no all-seed behavioural pass. All nine large fits cleared the registered *effect* gate. They had at least eight more correct answers under assistant than user and at least six more under restore than both user and sibling. On 35, 36 and 36 of the 36 paired tests each large variant also gave the correct alternative more relative support with the matching banks than with the sibling's. The average gain exceeded the required half nat. My predictions about overwriting the rolling contacts, a benefit from restoring the matching banks and no consistent four-read lead held up. Even the best restored count was only 32/72. No model chose when to protect itself. The assistant passage was supplied and the role signal affects other activity too.

## Checks and replay

[Cases](satchel_cases.py) include sibling swaps of just the name, job or object, two forms per question and a reset. The newer course holds out the test names. Items and roles are recombined, without a claim of blind vocabulary. A fixed speaker boundary, 12-piece maximum and printable alphabet are supplied. The forced log score including terminator is a separate comparison after greedy generation. There is no device interaction, fitting or charged run. [Rows by seed](metrics/satchel_prior_1.csv), [questions](metrics/satchel_questions.csv), [panels](metrics/satchel_panels.csv), [settings](metrics/satchel_settings.csv) and [decisions](metrics/satchel_decisions.csv) separate reset, verbatim output, both-sides success and the continuous signal.

Two attempts stopped on bitwise equality after the reset question. These were four reads seed 1 and one read seed 2. Replaying 12 identical reset inputs reproduced exactly the same free decisions while the largest post-query voltage distance was 0.00000023842. Keep both original stops in the ledger. The repeat checks identical reset input, identical generated answers, state gaps below the existing 0.00001 separation threshold and matched log margins below that threshold. The early strict completions keep their original checks. [First implementation](satchel_run.py), [four-read repeat](satchel_recheck.py), [other repeats](satchel_tolerance.py) and [recount](satchel_scores.py) are separate.

From this directory, with the verified private data directory in `$h`, run the following for an empty reproduction destination with the parents installed. Run post-course rows after the relevant [SPINDLE](SPINDLE.md) receipts exist.

```powershell
foreach ($i in 1,2,3) {
  foreach ($a in 'barebriefbase','bareequalres','bareballadlarge','onceballadlarge') {
    if ($i -eq 1) { & $py -I -B satchel_run.py $h prior $a $i }
    else { & $py -I -B satchel_tolerance.py $h prior $a $i }
    & $py -I -B satchel_tolerance.py $h after $a $i
  }
  & $py -I -B satchel_recheck.py $h prior fourballadlarge $i
}
& $py -I -B satchel_scores.py
& $py -B -m unittest test_satchel
```

[KEEPER](KEEPER.md) tests a different proposition. Can the same model learn to preserve or replace a slower electrical state using the delayed consequences of its decisions?

## After SPINDLE • first three paired results

[Free answers](metrics/satchel_decisions.csv) out of 72, seeds 1, 2, 3. The bare 52M circuit gave 28, 38, 43 after an assistant passage and 15, 11, 26 after the same passage from a user. Restoring earlier banks behind the user passage gave 27, 27, 43. Substituting the other history gave 0, 1, 6. The one-read circuit gave 26, 42, 44 after assistant, 9, 12, 25 after user, 21, 33, 46 restored and 1, 1, 9 exchanged.

All six met the registered speaker and bank contrasts. This localises a recoverable part of the error to the record that gets overwritten. The speaker-dependent rule is supplied. Even the best restored case misses 26 answers. The 5M circuit got 7, 10, 11 on all three user conditions. It showed no rescue.
