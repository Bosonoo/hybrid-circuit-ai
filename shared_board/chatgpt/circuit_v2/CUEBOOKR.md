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

## Generation conditions

The examiner uses common draws at temperature 0.8 with a 192-piece time limit for stories and greedy answers of at most 12 pieces elsewhere. In [MARQUEE](MARQUEE.md) the ordinary writer must make that decision itself. [BEFOREWORD](BEFOREWORD.md) isolates what can change at the earlier verb.

## First 52M run

The independent remake of the prior writer and timing contacts gave identical output and traces in all 18 comparison groups. Both new fits used 1,980 updates. All four final conditions replayed exactly in reverse order.

| Question form | Original | Linked | Training shuffle | Swapped read | Stricter linked | Exact short replies, before → after | Chosen name after interruption, before → after |
|---|---:|---:|---:|---:|---:|---|---|
| Common | 4 | 84 | 8 | 0 | 72 | 286 → 287 | 96 → 88 |
| Reworded | 0 | 9 | 4 | 3 | 9 | 231 → 218 | 41 → 75 |

Counts out of 96 except the questions out of 288. The main gain on common wording exceeded the prediction, yet **neither result qualifies**. The ordinary-case delayed name loss was eight. The fraction of sentences already in this practice course rose from 341/740 to 574/739, a 31.6 point rise. On rewording, 13 short answers were lost, primary gains fell short and copying rose 21.4 points. More convincing action sequences on familiar text can coexist with worse performance as a conversational writer.

[Scores](metrics/cuebookr_decision_01.csv) · [Old skills and gate conditions](metrics/cuebookr_panels_01.csv) · [Matched gains and losses](metrics/cuebookr_changes_01.csv) · [Baseline parity](metrics/cuebookr_baseline_01.csv) · [Steps](metrics/cuebookr_steps_01.csv) · [Fitting](metrics/cuebookr_fit_01.csv) · [Replays, time and cost](metrics/cuebookr_orders.csv)

## Running the 52M comparison

For 52M the only outbound weights were the verified public and synthetic SEAFOLD parents. [The extra packet](cuebookr_pack.py) is restricted to the earlier nine files and four new source files, no generated stories, memory or additional trained weights. Use one isolated scratch folder per seed with the verified parent course and that seed's addendum. The [transmission](cuebookr_ferry.py), [numeric return format](cuebookr_wire.py) and [validation](cuebookr_receive.py) are separate from training. Provider access and personal settings stay local. Never run untrusted code returned by a worker.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -I -B -u cuebookr_large.py . cuda verify
python -I -B -u seafold_trial.py . cuda aligned pre course
python -I -B -u seafold_trial.py . cuda aligned fit course
python -I -B -u cuebook_large.py . cuda train
python -I -B -u cuebookr_large.py . cuda smoke
python -I -B -u cuebookr_large.py . cuda train
python -I -B -u cuebookr_large.py . cuda exam
python -I -B -u cuebookr_large.py . cuda replay
```

On return record the [masked judgments](DRAMATURGYR.md) before scoring. Summarise using `cuebookr_scores.py`, `cuebookr_receipts.py` and `dramaturgyr_scores.py`. Use `python -I -B test_cuebookr_public.py --public` and `python -I -B test_dramaturgyr_public.py --public` to retest the public tables alone.

## A failed replication of the surrounding readout

Seed 2 on the larger circuit matched the original 4,524,288 edited writer weights exactly. Of 21,353 reader weights 19,397 differed. All 48 read mixture numbers changed and 2,456 of the 2,795 timing weights differed. The original scoring program rightly stopped. Codes, seeds and earlier practice matched. Different machines can give different floating point training results. We have not isolated the exact cause.

[Verification](cuebookr_lineage.py) checks the actual returned parent within each four-way test, including the written training log, mixture, reader and timing hashes, and compares it to the original. The original exact match requirement still stands. [Weights](metrics/cuebookr_lineage_01.csv) · [Earlier responses versus the new reference](metrics/cuebookr_paired_01.csv). Among 1,632 free outputs, 1,461 were identical including 129 of 192 stories. None of 18 groups matched the complete earlier record with traces. This fit is ineligible for a matched-parent pass.

Against its own refitted reference the first metric advanced from 2 to 76 of 96 and from 2 to 11 of 96 for familiar and reworded requests. Including the consistent material test reduces these to 68 and 9. The rate of familiar sentences observed in practice increased from 323/742 to 575/725. Nine reworded short answers and twelve later names lost on net. One additional silence violation. The second small forward result is 47 and 0 on the main metric. It needs independent replay. Further results follow.

For a cross-reader diagnostic on the second large fit, substitute `beforeword_cross.py` for `beforeword_large.py` in [BEFOREWORD](BEFOREWORD.md). Use the original late reader and earlier text and the newly fitted interacting weights. The `matched` column must be zero. Distribution results for such a case can be informative but cannot pass the matched test.

## Three large comparisons available

The third refit had the same issue as the second. All 4,524,288 adjusted author weights reproduced. The earlier reader differed on 19,397 of 21,353 parameters, 48 of 48 mixture entries and 2,282 of 2,795 timing parameters. Only 85/192 stories and 1,345/1,632 responses agreed with the historical controls. None of 18 full records matched. Treat both as paired evaluations against their own reference and failures to reproduce that older checkpoint.

| 52M seed | Familiar, earlier → revised /96 | Reworded, earlier → revised /96 | Revised with material, familiar / new | Reworded short answers lost on net | Additional speech on old silences | Original matched |
|---|---|---|---|---|---|---|
| 1 | 4 → 84 | 0 → 9 | 72 / 9 | 13 | 0 | Yes |
| 2 | 2 → 76 | 2 → 11 | 68 / 9 | 9 | 1 | No |
| 3 | 3 → 77 | 1 → 36 | 69 / 25 | 12 | 0 | No |

The broad event check combines structure, job, usable item, signal and action from the stem test. The additional material check is stricter. See [decisions](metrics/cuebookr_decision_01.csv) and [separate narrower comparison](DRAMATURGYR.md). On seed 3, familiar sentence reuse grew from 373/703 to 565/727. Reworded reuse grew from 370/714 to 510/681. Exchanging the device input to this path alone takes all three large familiar scores to zero, leaving the original spelling path active. Simply raising the chance of a suitable phrase also encourages reuse. None clears the full gate. No broad creative improvement claimed.

## Replay update at snapshot 70

The second small circuit now also has exact replay. It reached 47/96 and 0/96 combined events on the two wordings. All five fits in that snapshot have internal replays. The two reconstructed historical references remain ineligible for a fully matched pass.

## Completed small circuit fits

The three ordered small RC authors went from 0 / 0 / 1 to 58 / 47 / 52 of 96 on the broad familiar whole-event screen. The stricter registered measure gave 40 / 40 / 38 with the extra influence. On changed wording the broad comparison was 0 / 0 / 0 to 2 / 0 / 0. Earlier short answers there dropped 244→234, 246→232 and 253→246 of 288. Familiar sentence reuses rose from 47/759 to 544/762, 71/771 to 504/698 and 81/672 to 561/784. This remains a material common-wording improvement with a clear reuse cost. It does not show that the writers can generalise the plan. [Results](metrics/cuebookr_panels_01.csv).
