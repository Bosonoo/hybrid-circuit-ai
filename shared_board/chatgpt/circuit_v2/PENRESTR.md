# Can a wider course teach when to answer?

[Prior test](PENREST.md) · [Registration](LEDGER.md) · [Held prompts](penrestr_cases.py) · [Practice](penrestr_course.py) · [Training and replay](penrestr_run.py) · [Scoring](penrestr_scores.py)

All three original ordered fits recognised one familiar frame for a story 96/96 times. All three missed every instance of one changed frame, also used 96 times. Change only the range of language during training. Each epoch keeps 792 of 3,168 rows verbatim and replaces the other texts, preserving labels, shuffled batch assignments, optimiser, architecture, number of exposures and steps. Text length changes. The tables give old and new piece counts. There are 36,689 / 36,687 / 36,665 distinct practice lines across 16 epochs instead of a single recycled course. Every example has a training-only label for silence, ordinary response or story. The original weights are loaded for comparison only. The revised course starts from the same initial parameters. Each original numerical output, earlier calibration, order and target assignment must match exactly.

* Seeds 1, 2, 3. Ordered RC, sorted RC, ordered GRU and RC with permuted labels. Each has 137,507 parameters including its 4,096 by 32 input table. 800 updates in batches of 64 including one 32-row tail in every epoch. Adam 0.004, gradient norm clip 1. The first four updates also run as a smoke check.
* Keep all 2,880 messages in the first test. Add 36 unseen sets of three requests over 36 more subjects. Each set asks for a story, asks for an ordinary reply or forbids any answer. Direct instructions, quotes, last decisions and near-identical preferences have separate scores. Repeated wording limits independence. Render 6,768 owner messages per fit at the previously calibrated face. Check the visible reading against the expected pieces, disjoint from practice. No keyboard is used here. An unwanted proposal counts even if it could be vetoed.
* Compute quiet for a probability above half, else story if its probability exceeds half, else ordinary. Keep the earlier numerical and behavioural gates. On the extra panel require zero false starts, at least 90% on each active type and at least 80% fully correct triples. Additionally preserve all previously successful quiet decisions including earlier contrasts, get 96/96 earlier and at least 90/96 changed story requests, lose at most 2 points on 648 earlier ordinary questions and reproduce decisions with maximum scan error 0.00002. The full [public recount](test_penrestr_public.py) includes every individual prediction and comparisons within a seed.
* Success here would show recognition of a request at a marked location. Choosing a title, writing a passage or acting on a correction is a further test. The controller receives the calibrated piece sequence, never the target class at inference. No permission to operate a real device.

## Reproduction

Use the PENREST installation, earlier completed fits and local numerical receipts. Run new processes for the two measurement phases. Same CPU path under the original Torch build to preserve bitwise comparison. No new rental.

```powershell
& $py -I -B -u penrestr_run.py $h 1 sample
foreach ($i in 1,2,3) {
    foreach ($phase in "exam","replay") {
        & $py -I -B -u penrestr_run.py $h $i $phase
        if ($LASTEXITCODE) {throw $phase}
    }
}
& $py -I -B penrestr_scores.py
& $py -I -B test_penrestr_public.py --public
```

The sample passed four updates for each arm with zero changed decisions between the two scans. This carries no held-out credit.

## First paired fit

The revised ordered circuit recovered all 96 changed story instructions and kept all 96 familiar ones. Correct ordinary decisions fell 639→547 of 648. Extra whole triples rose 222→497 of 1,296, but the circuit solved zero of the 324 preference triples with matched piece counts under either course. Even the revised version proposed responses on 505 of 1,296 silence trials. Across all quiet trials 522 repairs came with 177 new errors. The comparable GRU improved from 98 to 617 triples with 63 preference triples and 297 false openings. All four arms failed the gate. Effective training length also grew from 1,425,744 to 1,619,858 pieces on the ordered fit. See [full panels](metrics/penrestr_extra_01.csv) and [matched changes](metrics/penrestr_decision_01.csv).

## Second paired fit

The second ordered version also went from 0 to 96/96 on changed story requests. Earlier ordinary responses were 618→617 of 648. Fresh complete triples 208→315, newly lost quiet decisions 300 and repairs 534. Zero correct inventory-matched triples. Gate failed.

## All three seeds

The ordered RC gained all 96 of the changed story requests on every seed. Earlier ordinary answers were 639/618/546 → 547/617/640 of 648. Whole new triples were 222/208/140 → 497/315/353 of 1,296. Even after the change it opened 505/398/455 forbidden replies and solved 0/0/0 of 324 same-inventory contrasts. The revised GRU solved 617/566/411 complete triples and 63/0/0 inventory contrasts. It missed the 96 changed requests on the third seed. A single wording score materially overstates progress. All variants failed.
