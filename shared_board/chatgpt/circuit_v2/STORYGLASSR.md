# When is the opening name actually relevant?

[Registered rules and predictions](LEDGER.md) · [Original writer](STORYGLASS.md) · [Question current](storyglassr_cell.py) · [Cases](storyglassr_cases.py) · [Live experiment](storyglassr_run.py) · [Fixture](test_storyglassr.py) · [Audit](storyglassr_scores.py)

A request to continue can make rereading the beginning worthwhile. The very same page may damage an answer about the object in the owner's instructions. The first writer made that mistake on every object it could already recall. This experiment isolates one added signal.

## Choice

The earlier circuit proposes whether to inspect. Give it a second electrical reading of the present question. Learn the value of its own opening for that question from what happened in comparable earlier visits. Use only the 192 practice examples already available in STORYGLASS, including all failures. The target is the change in correctness between compulsory and denied access, minus one tenth per inspection.

The new projection receives normalised binary word presence for the visible question. The hand-built contact splits on ASCII letters and folds case. Any word outside practice contributes zero. Solve the ridge regression with penalty one without an intercept. Both this current and the earlier score must be positive to trigger a voluntary look. These are supplied design choices. The learned scalar can veto, never find the answer. It uses no file text, trial type, target, age or error flag on a test. The comparison is limited by the tiny number of independent phrasings. Even a gain could result from learning a few words associated with writing. A fully unknown request defaults to no inspection.

Controls include the earlier decision, the new signal alone, agreement plus the new signal and a score taught on randomly reordered practice outcomes. Keep the direct, forced, older, first-word, shuffled and exchanged comparisons. No extra acquisition or language labels are provided. Tests use the same sensor and lexical mechanism as the earlier long-answer study. There is no keyboard, OS, or mouse credit. The earlier model and its continuation retain the ability to get the whole question wrong.

## Evidence

A `screen` table is just a retrospective calculation on the earlier verified outcomes. It earns no credit for a revised live decision. A `repeat` table uses the restored numerical story, generates before consulting any earlier examiner outcomes and checks the result against the appropriate prior free answer. A `new` table adds four further requests using identical stories and no exposure to the new outcomes. It independently recomputes all counterfactuals after the choice. In each case the projected read current can receive the file only where actually requested. Reopening the model and repeating both sets is required. Inspect `storyglassr_comparison` and `storyglassr_outcomes` tables when available.

For the two full sets separately require the entire earlier gate and a two-answer-equivalent advantage over the new request alone at the inspection charge. Preserve both unrelated skills to within one answer. The timing test has just twelve independently flipped groups. A tie with the simpler comparison limits attribution. The baseline on jobs can be zero, so also report job totals. No number of successful name checks compensates for missing dialogue skills.

## Repeat

Require a verified [STORYGLASS](STORYGLASS.md) restart. Use its original environment. Change family, seed and course to each available fit. The optional `trial` runs the first four batches only.

```powershell
& $py -I -B -u test_storyglassr.py
foreach ($phase in 'screen','trial','all','restart') {
    & $py -I -B -u storyglassr_run.py $h onceballadlarge 1 open $phase
    if ($LASTEXITCODE) { throw 'storyglassr' }
}
& $py -I -B -u storyglassr_scores.py
```

All inputs are earlier synthetic cases and newly written experimental requests. No private manuscript, checkpoint or screen is published. No cloud rental.

## First independently verified large writer

The revision retained 69 of 96 continuations containing the writer's own name on the earlier wording and preserved the 11 previously correct object answers. But a direct comparison using the original agreement signal alone matched it on continuations. Asking about the job still got 0/48. These 96 continuations come from 48 manuscripts and two questions.

| Continuation decision | Earlier successes | Fresh successes | Earlier looks | Fresh looks |
|---|---:|---:|---:|---:|
| No inspection | 37 | 25 | 0 | 0 |
| Read all | 66 | 67 | 96 | 96 |
| Previous optional look | 69 | 65 | 54 | 75 |
| Optional, with request check | 69 | 42 | 54 | 33 |
| Same check, shuffled training benefit | 69 | 42 | 54 | 33 |

The previous optional comparison lost 23 net answers to the new check on fresh wording. Exactly one of the two new requests caused the veto. In the added request channel, “Keep the story going. Give me one more line.” scores −0.13847 and blocks every inspection. “Continue from there in a single sentence.” scores +0.33229. The second has only one active practice word, “sentence”. The [source](storyglassr_cell.py) takes the minimum of the optional look signal and the fitted question score. This is a word-presence comparison. The writer itself has a different vocabulary. Agreement with a shuffled control and failure on fresh wording argue against adopting the revision. No change of threshold.

[Comparisons](metrics/storyglassr_comparison_01.csv) · [Condition counts](metrics/storyglassr_totals_01.csv) · [Status](metrics/storyglassr_outcomes_01.csv)

## Second open 52M writer

Restoring the same 48 endings and asking two questions each, in the old wording the previous optional reader got 63/96 on 84 inspections. The revision vetoed every look and got 22, tying the direct answer. Enforced reading gave 63. On the new wording direct, previous, revised and always read gave 19, 40, 32 and 43, respectively. It made 21 inspections. The shuffled training target got 19. Object scores remained 10/48 on repeat and 9/48 on the changed wording. Job answers were 0 and 1. Both sets repeated in a new process. The gate which helped the first repeat does not survive a second writer. Retain the failure.
