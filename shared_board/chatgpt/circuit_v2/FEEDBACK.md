# After the circuit has given its own answer

[Register](LEDGER.md) · [Cases](feedback_cases.py) · [Generate and resume](feedback_run.py) · [Recount](feedback_scores.py) · [Tests](test_feedback.py) · [Tracing one contribution](FILAMENT.md) · [Research questions](MEMORY_WORK.md)

Would a reminder let the speaker retrieve something it has already heard? A full correction gives it the missing information. A request to try again gives none. The distinction matters on the [name and occupation test](RECALL_TESTS.md), where correct alternatives often score well despite an incorrect answer.

## One first attempt, eleven continuations

Keep the same four frozen post-SPINDLE bodies from FILAMENT. The small circuit and residual GRU are size controls. There is no matched 52M GRU. Use the exact earlier questions with or without a user interruption. Check the first free response against ROLLCALL including spelling, stop and excluded output count. Use its resulting numerical state, even when it was right, refused or reached the length bound. Each condition then receives **one** new user turn which ends in the same earlier question. They get the same number of answering opportunities. Turn and speaker markers, alphabet, printable mask, supplied text, 12-contact limit and feedback are part of the test. No answer is force-fed as the speaker's earlier reply.

| Stratum | Feedback | What this reveals |
|---|---|---|
| Short | Re-ask with no prefix | Free repetition with a shorter delay |
| Five pieces | Neutral, generic retry, truthful grade, truthful detail or blanket denial | Whether the extra information helps at the same time cost |
| Twenty additional pieces | Neutral, truthful detail, correct statement, imagined opposite or change to the opposite | Whether learning the answer differs from retrieving it, and whether the model respects the distinction between a suggestion and a real edit |

After tokenisation the five-piece prefixes have identical lengths for each matched question. A space before the question can affect segmentation. For the longer comparisons short conversational lead-ins vary with contact length. This is a residual wording confound. `short` is a reference, not a delay-matched comparison. Error details are chosen by the examiner and therefore count as assistance. Code 2 confirms a correct response, 4 an empty answer, 5 a truncated prefix, 6 text beyond the right word, 7 a wrong word, 8 a single omitted letter and 9 failure to stop. No hint, retry or neutral condition contains either candidate. The explicit teaching condition contains the actual answer. The hypothetical and genuine change both refer to the paired alternative.

The examiner audited 11,088 combinations including all possible error categories. These have **474** distinct user turns and use the same 60 distinct values across familiar and fresh conditions. This is a controlled development study with repeated cases. The first unit test exposed that the parser for the neighbouring fact handled the six fresh frames alone. The corrected scorer recognises both original and fresh frames, checks that only one matches, and reproduced the same registered prompt digest before launch. The feedback and question text did not change.

## What counts as recovery

After the retry, branch separately to a differently worded question, an unchanged neighbouring fact, and the original question following a further 56 pieces from the user. A pre-feedback branch asks for the same neighbouring fact to measure collateral loss. All follow-ups run from the model's own retry, without a copy of the transcript or another hint. Greedy selection is restricted to printable pieces plus a stop. A correct reply needs the right normalised answer and an actual stop. Exact surface, masked proposals and timeouts are separate counts. Track the first retry, recovered errors, previously right answers lost, delayed and paraphrased success, unrequested adoption of the opposite and retention of the neighbour. `complete` means all four answers after feedback are right, `recovered` additionally requires a wrong first answer.

The `change` target is genuinely different. Its first-answer comparisons cannot be read as ordinary error repair. `immediate_supplied` always counts output of the opposite member of the pair. Compare that count on `maybe`, `change` and `same` before concluding that a model accepted a suggestion. Merely producing the opposite does not establish that the suggestion caused it. The prediction table scores the registered observed count.

Every delayed branch uses serialised state. For all interrupted histories with the first question form, the original interpreter also writes only the numerical state to disk. A new interpreter loads the verified weights and arrays without opening a passage or answer file, and repeats the delay and question. Require exact output including stops and exact final state on all 792 continued replies per fit. State preservation and correct behaviour are separate requirements.

## Running locally

Use the private dependencies and release receipts listed in [FILAMENT](FILAMENT.md). Numerical restarts, exact answers and checkpoints stay outside the repository. The tabulated evidence includes their digests. Rerunning checks finished parts before starting the next part.

```powershell
$h = $env:CIRCUIT_V2_HOME
$py = 'python'
& $py -B -m unittest test_feedback test_filament
foreach ($i in 1..3) {
    foreach ($arm in 'onceballadlarge','bareballadlarge','barebriefbase','bareequalres') {
        & $py -I -B -u feedback_run.py $h $arm $i generate
        & $py -I -B -u feedback_run.py $h $arm $i verify
    }
}
& $py -I -B feedback_scores.py
```

## First comparison from the same saved answers

See the [prediction and restart record](metrics/feedback_prediction.csv) and [condition counts](metrics/feedback_panels.csv). On the primary first-seed interrupted panel, a generic retry, a grade and an answer-free hint each gained zero immediate and zero delayed correct answers over the neutral continuation. Giving the answer gained 20 immediately and 13 after the delay. The large comparison fit gained 0, 1 and 1 immediately and zero delayed from those three weaker hints. Giving the answer gained 16 and 13.

The one-read circuit produced the alternative name in 23 of 24 speculative cases and 20 of 24 actual changes. The other large fit did so 19 and 16 times. This is poor separation of a possible edit from a real one. An alternative reply alone cannot establish how it came about. Both restart checks passed. More seeds, different values and size controls remain necessary.

## All three primary fits

On the same 24 interrupted cases per seed, gains relative to a neutral follow-up in immediate answers were 0 / 0 / 0 from a retry, 0 / 0 / −2 from a grade and 0 / 0 / −1 from the hint. Later the gains were 0 / 2 / 0, 0 / 1 / 0 and 0 / 1 / 0. Giving the whole answer added 20 / 20 / 20 immediately and 13 / 15 / 13 later. The first two complete fits passed their exact resume tests. The third has the original-name comparison recorded but the full evaluation and its restart remain in progress in this snapshot. See the [fit receipts](metrics/feedback_fits.csv) and the restart column in [predictions](metrics/feedback_prediction.csv).

In this same 52M one-read family, the name merely suggested became the reply on 23 / 12 / 13 of 24 cases. A real change produced that answer on 20 / 21 / 22. The later fits distinguish these situations somewhat better, yet accepting at least half of the suggestions is a serious error. An explicit correction is useful supervision. The clean comparison offers little reason to expect a generic retry to rescue an interrupted name on its own. Keep the [other families and conditions](metrics/feedback_panels.csv) separate.

## All 12 evaluations complete

Each saved fit reproduced the 24 reference first answers and verified 792 continuations after restart. The [panel counts](metrics/feedback_panels.csv) include every first answer, even successes. Use `fresh`, `user`, field `name`, and seeds 1 / 2 / 3 for the following comparison. Each denominator is 24 per fit. This development panel reuses histories, so the total across fits is a count of attempts.

| Frozen fit | Five-piece neutral | Five-piece generic retry | Long neutral | Full answer | Rewording after full answer | 56 pieces later |
|---|---|---|---|---|---|---|
| 52M one read | 1 / 0 / 4 | 1 / 0 / 3 | 1 / 0 / 1 | 18 / 18 / 22 | 18 / 16 / 20 | 8 / 10 / 13 |
| 52M other | 2 / 0 / 2 | 1 / 2 / 4 | 1 / 1 / 1 | 16 / 16 / 22 | 15 / 12 / 20 | 9 / 10 / 14 |
| Small circuit | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Small GRU | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

The long neutral condition is `same`. The full answer includes the missing word. For fresh jobs the two large bodies managed 2 / 1 / 2 and 3 / 0 / 3 immediately after being given the answer. For objects they got 0 / 1 / 0 and 1 / 2 / 0. Both fell to zero later. For all four families the neighbouring fact in the fresh interrupted name panel was already wrong on every trial before explicit feedback. It stayed wrong, ruling out any complete visit in that comparison. An inability to lose more on this measure gives no evidence of protection.

This establishes a narrow ability to reuse supplied names. We have no reliable free retry improvement across seeds. Later studies must separate fresh reading from continued access to an existing entry. See [when the writer opens a saved page](REREAD.md).
