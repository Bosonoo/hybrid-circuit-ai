# Use visible punctuation as an event boundary

In the first two SALTER seeds on far wording the earlier reader often has the right tool immediately before a question and misses after reading it. This is a new experiment about event boundaries. Keep WICKERR and SALTER unchanged. Do not tell the learner where statements end and the question begins. Let it see generic sentence punctuation after each incoming word. The original messages and letter currents are unaltered. At inference there is no early exit, hold command, dialogue parser, selected sentence or question label. The output is still three supervised classifications of the same situation across four prompts. An ability to ignore disturbances would not establish the ability to follow a question that changes the required action.

Use the WICKERR varied data stream and same window. On each seed 1, 2 and 3 cross two changes. First stop the three-word evidence window at a full stop, question mark or exclamation mark, padding missing later evidence with zero. Second let the short-lived trace binding two words decay to zero at the mark. Both the accumulated associations and the accumulated inquiry survive all marks. Compare the four combinations. Include an otherwise identical version with both boundary operations one word late. Use the same linked and pooled control for the joint change. Give a GRU the extra marker with its new input weights initially zero. Keep the verified original no-mark runs including the older GRU. No recalibration on tests. Match 1,024 updates, example order, initial trained coefficients, optimiser and restart check at update 100 plus 10, check streamed and parallel computation, hidden label and future-mask checks, repeat in a fresh process.

Use the full seven earlier panels. Add the full far question moved in front of the account with its own punctuation, and a stress test with internal punctuation removed on the far panel. Also introduce two entirely new wordings differing only by question at the end on familiar statements. Freeze their literal text and assignment before first fit. Include one question about the wrong tool in a quotation as an extra distractor, asking for the functioning one. No future labels or same-story answers enter the current trial.

Require the joint boundary arm to earn 80/96 arrangements, 38/48 owner pairs, 16/24 groups, 12 more owner pairs than pooled and at least 35 successful item-retaining role transfers under swaps per seed on common, novel, far, gaps, qualifier, front and the new endings. Reversal, punctuation removal, quoted distraction and explicit negation are separate stress scores. To claim an effect of correctly timed marks require at least 15 more complete far worlds than both original and delayed marks in every seed and losses of at most three on common and novel. To attribute to one pathway require at least ten more far than with only the other pathway. Require five more groups on changed main panels than the punctuation GRU before an advantage claim. Keep all incomplete or negative outcomes. Predict that cutting the three-word window helps more than resetting the short binding trace. Unrecognised questions may still contribute unwanted evidence even when separated by a mark. Expect the full transfer gate to fail. One local series, zero additional spend, 17 GiB free floor.

## What is allowed to change

The [sensor](caesura_cases.py) supplies an end mark only when the delimiter is observed. Whitespace alone closes a word. Punctuation carries no semantic or answer key. In [the recurrent update](caesura_cell.py) the marker operates after the current word. For the inquiry condition, pending keys receive zero later word voltages once their own sentence has closed. They still mature after three ticks. For the memory condition the short trace is cleared after use, preserving the link matrix. The joint and delayed controls apply both changes. In all four cases the signals from a later question can still change the answer. In the GRU comparison the new sensor is wired through 48 initially neutral extra weights.

A linked circuit has 15,559 coefficients and 1,397 state values including four boundary marks. The new GRU has 15,708 coefficients and 36 state values at word boundaries. The GRU has a smaller state. The original three comparisons get no punctuation and use the already verified equivalent WICKERR weights without fitting again. All tests classify the job, tool and effect. The correct effect is determined by the tool. The three supplied class labels teach the component. The labels are absent at examination. No general reading or writing credit.

## Reproduction

The [runner](caesura_run.py) and [numerical report](caesura_scores.py) require the original WICKERR comparison. Each run opens the appropriate private archive using `CIRCUIT_V2_HOME`. Use the same numerical environment as that study. After all files are generated the [audit](test_caesura_public.py) only needs the public repository and the [decision rules](caesura_totals.py).

```powershell
foreach ($seed in 1,2,3) {
    foreach ($phase in 'check','pre','fit','exam','replay') {
        python -I -B caesura_run.py $env:CIRCUIT_V2_HOME $seed $phase
        if ($LASTEXITCODE) { throw $phase }
    }
}
python -I -B caesura_scores.py
python -I -B test_caesura_public.py --public
```

Trial status is open until a locked replay is available. Marks of -1 on the reused baselines indicate absent sensor input. Their zero prior column is a placeholder, with earlier panel equality checked record by record against the original test instead.

## All three held replays

The complete comparisons failed on every seed. The full stop did help one hard question family. It also damaged another. These are complete arrangements out of 96, in seed order. Each needs all three answers.

| Wording | Previous window | Two boundary changes |
|---|---|---|
| Familiar | 87, 92, 88 | 96, 96, 96 |
| First rewording | 67, 51, 64 | 1, 63, 8 |
| Further rewording | 6, 6, 11 | 42, 52, 48 |
| Reverse | 6, 7, 3 | 2, 0, 2 |
| Negation | 48, 37, 33 | 76, 79, 79 |
| Second new ending | 85, 69, 75 | 92, 88, 86 |

On the first rewording, changing the inquiry window alone gave 0, 22, 0. Changing the binding path alone gave 57, 35, 36. On further wording these controls gave 40, 40, 42 and 20, 56, 48. Moving the question to the front gave 42, 52, 48 with both changes, while removing internal sentence ends gave 0, 3, 43. Punctuation prevents some accidental associations. It does not teach reversed relations. The GRU was weak even on practice, so this does not show an advantage over a trained general recurrent reader. Retain the earlier controls. [Panel results](metrics/caesura_panels_01.csv) and [gate](metrics/caesura_decision_01.csv).
