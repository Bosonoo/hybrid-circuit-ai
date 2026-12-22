# Could the writer learn which checks will actually help?

[Registration](LEDGER.md) · [Program](checkgain.py) · [Tests](test_checkgain.py) · [Earlier choice](FORELEAF.md) · [Lost answers](RECALLWATCH.md)

**The answer depends on the question.** In five available large fits a new selection rule would have repaired 20 explicit continuations and damaged none, but ruined 23 answers to questions about the requested object. Changing the selection alone cannot pass on at least three of those five fits even with perfect hindsight.

This is a calculation on recorded alternatives. The earlier writer had already answered from the same saved starting state with access granted and denied. It had also answered after making its ordinary choice. We verify the ordinary decision and answer grades against the matching branch for every question. The examiner can then ask how another choice would have scored. We did not train a new writer, operate a hand or carry the new decision into later turns. This cannot establish that the companion has started using a new policy.

## One decision per opportunity

Teach a single signed current per fit from both development panels, 48 starts, four questions per start. The three inputs are the existing access current bounded with tanh, agreement between a provisional spelling and its fading early trace, and the count of provisional pieces divided by 12. Use the three values, their pair products and triple product. Apply column centring and scaling on practice only, standard deviation floor 0.00001. Fit ridge 1 plus an intercept to the measured change in correctness from opening, minus 0.1. Inspect when positive. No task ID or correct answer enters a decision.

On the 48 transfer starts, compare the prior choice, the old probability control, compulsory, denied, each feature alone, removing explicit agreement, shuffling lesson outcomes within question and panel, and exchanging only agreement between generations of one prompt. The earlier current still contains agreement. Repeated wordings include the explicit continuation and the job question. The name and item questions change. Transfer prompts and earlier totals were visible before this analysis. The provisional wording, earlier learned circuits, exam clock and spelling surface are inherited. A visit costs a tenth of a correct answer in the comparison. The count of steps is how many provisional pieces were produced, with a stop counted where applicable. It does not measure physical time.

## First matched 13 fits

Name plus the explicit instruction to begin another sentence with the name, each 48. Strict requires useful information in the displayed draft, failure on direct and blank and the other answer on exchange. A strict fresh sentence must also avoid copying. The continuation question explicitly requests a name, unlike [SEQUEL](SEQUEL.md). Same invitations recur across fits.

|52M fit|Checks /96|Correct|Fixed / harmed|Strict fresh sentences|New score|Prior|Best control|Perfect-choice margin over best|Object loss /48|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Open 1|14|52|3 / 0|2|50.6|49.3|53.1|4.9|4|
|Open 2|13|51|3 / 0|1|49.7|50.1|50.1|0.6|0|
|Open 3|13|43|6 / 0|2|41.7|39.5|41.4|1.0|10|
|Early 1|20|50|8 / 1|6|48.0|46.2|46.8|10.6|9|
|Early 2|8|53|2 / 0|0|52.2|51.4|51.5|1.3|0|

The strongest control on Open 1 happened to be the exchange. The registration expected compulsory inspection to beat the new rule here. It scored just 35.4. The other best controls, in order down the table, were the old choice, drive alone, drive alone and removing explicit agreement. Even perfect selection could gain only 0.6, 1.0 and 1.3 on three of the fits because the recorded answers themselves were weak or the baseline was already near the ceiling. Early 2 had no strict fresh sentence available. The upper bound charges the same cost and assumes hindsight about both answers. It is never fed to the learner.

The small circuit on open seeds 1/2 proposed 0/2 checks and got 11/5 correct. Its early fits proposed 2/36 checks and got 7/7 correct. The smaller GRU made zero checks on the four main sets with 1/4 correct answers open and 2/4 early, each out of 96. This GRU does not match the larger writer in size. All 13 missed. The same misleading object choices did not cost a single answer on the five large practice sets. No tested fit earned promotion.

## Reproduce without private inputs

`python -I -B test_checkgain.py --public` verifies the fit separation, paired outcomes and every available coefficient and choice. `python -I -B checkgain.py --build` refreshes it after changing the underlying public evidence. The [fitted coefficients](metrics/checkgain_coefficients_01.csv), [per-case decisions](metrics/checkgain_predictions_01.csv), [control scores](metrics/checkgain_comparisons_01.csv) and [coverage and outcomes](metrics/checkgain_outcomes_01.csv) retain missing fits. Continue to subsequent numbered files for the other rows. Scalar scores ending in `10` use tenths. No additional training collection, real screen or rental.
