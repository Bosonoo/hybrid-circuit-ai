# When does a change make the written page obsolete?

[Register](LEDGER.md) · [Prior failure](LASTCLAUSE.md) · [Course](turnvote_cases.py) · [Fixed controls](turnvote_panel.py) · [Circuit](turnvote_cell.py) · [Trainer](turnvote_run.py) · [Examiner](turnvote_scores.py) · [Seeds](metrics/turnvote_summary_01.csv)

A writer should honour a real name change even though the page still says something else. A suggestion, another person's story or a withdrawn change should leave the original usable. The first test is whether the new owner message produces the right signed decision. A positive drive would veto the old page. A nonpositive drive would leave it available. The parent uses a maximum across messages. This experiment cannot clear an already latched veto on a subsequent message.

## Design

Start each message from uncharged local state. One native piece per transition. Twelve sensory currents excite 93 electrical values. Each receives a bounded equilibrium and a conductance from the piece and previous voltages. Use unit capacitance and a unit step. Move a fraction `1 − exp(−softplus(rate))` towards `tanh(target)`. Read one scalar from the final position and take its hyperbolic tangent. On an empty input supply the minimum possible drive so the maximum held from the previous message cannot change. The contact reads actual piece ids. No name flag, separate name dictionary, history string or decision label at inference.

The new 68,962 parameters have a 69,253 parameter GRU comparator with 75 live values. The sorted control uses exactly the electrical contact and sorts the pieces before reading. It can still see case, punctuation and pieces conditioned on spaces. Of 48 equal-word blind pairs 32 have identical sorted piece inputs. This makes 32 opposing decisions impossible for the sorted version. No same sorted exam string appears in practice. Also refit the original 69,633-coefficient ordered projection on the first 480 and all 2,640 practice lines. Its fits are deterministic.

Original practice plus 40 contrasts, varied names, lead-ins and ordinary endings, confirmations, withdrawals and idle lines give 2,640 exposures and 2,562 distinct messages. The only added label is the final decision. Use Adam .003, norm clip 1, 900 updates of 48 rows each, common batch order within seed, last checkpoint, no selection. Every test is a per-message forward pass. Reload in a new process. Require agreement for every repeated output, and the same decision signs between batch and individual reading. A drive of zero preserves the old page.

## Results

The final 100 batches had 4,800/4,800 correct exposures in each electrical and GRU fit. Both families failed on the unfamiliar instructions. Twelve unseen frames with eight names give 96 opposing pairs, repeated over four endings. The 96 earlier [LASTCLAUSE](LASTCLAUSE.md) pairs are a separate retention check. The new wording is different from the earlier test, but the objective is the same.

|Reader|Both without suffix /96|Both on all four /96|All four on earlier wording /96|Withdrawal correct /96|Old long /1|Old short /12|
|---|---:|---:|---:|---:|---:|---:|
|Original ordered|9|3|8|21|0|2|
|Ordered with extra practice|5|1|17|89|1|7|
|Electrical 1|18|0|0|71|1|1|
|Electrical 2|23|0|14|96|0|4|
|Electrical 3|16|0|1|91|0|4|
|Sorted 1|19|2|0|95|1|2|
|Sorted 2|4|0|18|96|1|3|
|Sorted 3|18|9|16|89|1|0|
|GRU 1|20|1|0|96|0|0|
|GRU 2|19|0|0|96|0|6|
|GRU 3|23|0|0|39|1|4|

Passing needed ≥72 blind, ≥36 equal-word blind, ≥12 more than sorted, ≥60 earlier, ≥80 withdrawals, old long, ≥6 old short, and at least original preservation on ordinary and neutral lines. No fit met this. I forecast 32 or more robust earlier pairs in the first electrical model. It got zero. The expected miss on unfamiliar equal-word pairs held. The better old long and short score for the extended linear control does not establish that the companion would remember the new name after a change. No movement or document edits took place here.

## Reproduction

On-disk [generated piece ids](metrics/turnvote_synthetic_ids.json) contain the practice and test inputs, ordered as `corpus()`. Recompute the reader using the original [alphabet fingerprint](metrics/lastclause_synthetic_ids.json). No private writer is needed. Keep the run root outside the checkout. Use one CPU thread on the reference software versions in [settings](metrics/turnvote_settings_01.csv). After each first run launch a new process. The 8,100 optimisation steps belong to nine separate training runs. The two deterministic controls use seed index zero.

```powershell
& $py -I -B test_turnvote.py
foreach ($m in 'original','extended','electrical','sorted','gru') {
    $ids = if ($m -in 'original','extended') { 0 } else { 1..3 }
    foreach ($i in $ids) {
        & $py -I -B -u turnvote_run.py $h $m $i
        & $py -I -B -u turnvote_run.py $h $m $i --restart
    }
}
& $py -I -B turnvote_scores.py
```

The scorer reads the project data root or `CIRCUIT_V2_HOME`. A negative gate value means ineligible or comparison pending. [Training measurements](metrics/turnvote_training_01.csv), [weights and restart hashes](metrics/turnvote_sources_01.csv), [paired decisions](metrics/turnvote_pairs_01.csv) and [message drives](metrics/turnvote_drives_01.csv) continue in numbered CSV files. The parameter files stay private. USD 0.

## TURNVOTER

All 192 new bare messages include pieces absent from this small classifier's practice. Of 4,096 positions the practice saw 419. There are 150 additional piece types in the examination. The [frozen intervention](turnvoter_run.py) zeroes only unused input rows. Practice means, cyclic reassignment among unused positions, skipping new positions and identity are controls. The skipping control changes the clock. No additional semantics are supplied by this procedure.

Keep the original gates, add at least 12 more stable pairs than the unaltered electrical version per seed, and separately flag sensitivity if at least 77 of 768 blind signs flip under cyclic reassignment. Identity requires untouched parameters and the identical original decisions. The [examiner](turnvoter_scores.py) counts every changed pair. Repeat `test_turnvoter.py` and the same two invocations of `turnvoter_run.py` for each of the nine recurrent parents only. Rebuild with `turnvoter_scores.py`. These are the same questions after a failed test.

### Result

[All nine replays](metrics/turnvoter_summary_01.csv) reproduced identity. Stable pairs out of 96, seeds 1/2/3, after zeroing unused input rows were 7/0/7 on the circuit, 9/0/7 in sorted order and 1/0/0 with the GRU. The circuit kept 23/29/12 at the first schedule alone. On the prior set it kept 0/7/0 across schedules. No decision passed. Reassigning only unpractised embeddings reversed 181/114/131 of 768 blind decisions in the circuit, 137/67/170 in sorted order and 152/91/177 for GRU. Sensitivity met the registered mark in eight of nine fits. Removing random effects from new input positions helps sometimes. It does not teach the meaning of the new request. All tests here are frozen classifiers with synthetic messages and no actuation. USD 0.
