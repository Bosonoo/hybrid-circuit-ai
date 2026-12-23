# CUEBOOKR · Let the job and the available tool influence the action

One revision, registered at 04:54:06 UTC on 23 December after [the first timing diagnosis](VERBCLOCK.md). [Ledger](LEDGER.md) · [Earlier control](CUEBOOK.md). This is a test of short synthetic stories and their related questions. A success here would still leave ordinary conversation, safe desktop delivery and sustained creative writing open.

## One writer

Preserve every parameter of the previous writer and its 24,196 learned contact coefficients. A bank of 192 new signed interactions receives the square root of the author's pre-read probability for each piece ever emitted as a practice answer, together with the speaker onset. A second input is the three existing reads over 131 terms each. Multiply their bounded responses element by element. Transform the result with a linear readout and bound each additional output current to ±10 with a scaled tanh. Only the final projection starts at zero. For n response columns, train 192 × (2n + 395) new coefficients, with no extra recurrent state. All other words are still possible. No code writes in an action verb, resolves a story, chooses a plot or tells the writer what it has chosen.

The initial condition, held practice, 1,152 first replies, four-way contrasts and shared random draws come from CUEBOOK. There is still a fixed word-contact interface, a fixed practice vocabulary for the reads, a separately trained timing switch with supervision for when to use each read, an established author, and a teacher prefix in training. At test each writer receives only its own emitted pieces. These are text trials with earlier staged readings. No desktop performance is inferred.

Compare the learned CUEBOOK switch with the additional path off (`base`), on (`linked`), fitted with evidence permuted by whole reply (`permuted`), or fitted correctly but given a paired opposite device situation only through the new path (`exchange`). The last case is an examiner intervention. The true request still reaches the writer and the original switch. Across all fits count any changes to the baseline, joint story measures, exact questions, actions, previous skills and silence. Preserve expression failures even where an intervention helps.

## Audit

* [Fit](cuebookr_fit.py) on every supervised output piece including stop in 72 batches of 16 histories. Exact remaining logit mass goes into the loss. Require agreement with a full-vocabulary loss within 0.00002 on the checked positions. Replay each teacher prefix in order. Check the zero-weight path against the first switch before fitting. The first gradients should reach the final projection. The second must reach both inputs. Fit 12 epochs, Adam 0.008 with clip 1, batch 256 and a partial final batch. Once the author has produced the teaching distributions, all new fitting uses CPU float32. [Cell](cuebookr_cell.py) · [Visits](cuebookr_read.py) · [Examiner](cuebookr_scores.py).
* [First smoke](cuebookr_run.py) on the small seed 1 checked 1,174 labels on 32 replies, 535 output columns, 281,280 added coefficients and maximum loss gap 0.00000321. Three updates in each arm passed the gradient checks. No performance claim from the smoke. Run the ordinary and reverse examinations in fresh processes. The candidate must reproduce the previous baseline, including traces, before earning a pass.
* Per wording and seed require at least 15 more stories of 96 with the role, instrument, structure, signal and any known compatible action than both baseline and shuffled practice. Require a loss of at least ten from exchanging the new evidence, and at least ten stories including a consistent material without rivals. Require losses at most five for structure, three for exact questions, three for delayed names and one for each earlier task, with no new broken silence. Reject an increase of more than ten percentage points in the share of sentences seen in practice. The original narrower action metric, new word combinations and gains against all losses are separate. Predict improvement on familiar wording but a missed gate.

## Reproduction

Use [the same environment and data](CUEBOOK.md). Wait for the ordinary CUEBOOK replay on each fit. No checkpoint is in the repository.

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
& $py -I -B -u cuebookr_run.py $h barebriefbase 1 smoke
foreach ($a in "barebriefbase","bareequalres") {
    foreach ($i in 1,2,3) {
        foreach ($phase in "train","exam","replay") {
            & $py -I -B -u cuebookr_run.py $h $a $i $phase
            if ($LASTEXITCODE) {throw $phase}
        }
    }
}
& $py -I -B cuebookr_scores.py
& $py -I -B test_cuebookr_public.py --public
```

Run the last two steps only when measurements exist. The last step uses only published numerical tables. The larger writer needs the same numerical path as its original comparison. It is ineligible for an ordinary small CPU rollout.
