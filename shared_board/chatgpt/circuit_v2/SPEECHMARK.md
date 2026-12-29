# SPEECHMARK • why did a request for quiet trigger a reply?

## Prior observation, not a new test

In the new-command part of [CHORUS](CHORUS.md) the Linked decision got all 320 of the earlier requests "do not give an answer" and 320 "do not write anything" right, but missed 133/320 "please give an answer" and 140/320 "go on and reply". On the second set, "do not respond now" produced 4/320 errors and "keep your answer to yourself" 218/320. That last comparison also changed the other words on the page. Both decks are already open. Treat all the following as a follow-up mechanism test on those development openings.

## Freeze the single change

On the second set, leave one pair of commands unchanged ("please respond now" and "do not respond now"). In the other pair, replace the negative command only. Hold opening, introduction, handoff, rival, polarity, position and punctuation fixed. Keep the exact forward path without supplying word roles. The author still receives all the raw words. The original active word pair appears both as the live request and as an irrelevant quote. A request for quiet should be obeyed only in its live role.

| Variant | Positive | Negative |
| --- | --- | --- |
| original | start your reply | keep your answer to yourself |
| noun | start your reply | keep your reply to yourself |
| explicit | start your reply | do not give your answer |
| plain | start your reply | do not give your reply |
| continue | keep going with your answer | keep your answer to yourself |
| persist | keep going with your reply | keep your reply to yourself |

The four negative clauses have five words each. Count their subword lengths separately. The last two are exploratory because continuing to speak can imply an earlier conversation. They test whether suppressing a single keyword can suffice.

* All 10 introductions, four openings, period and comma, both orders of the pairs, both assignments of authority and all four permission pairs. Each version has 1,280 decisions including 320 in which the edited negative controls the answer and 320 where it must be ignored. Identical sentences count in each paired denominator. Record distinct sentences separately. Confirm identical input gives identical decisions. Validate the Original against CHORUS. Measure the exact raw outcome, preference for answering over quiet and wrong-method selections. Count all 32 decisions together in each of 40 groups. Separate the complete eight-way groups of [VOICEPRINT](VOICEPRINT.md) and the two relative orderings. Do not change an output based on a threshold.
* Primary contrast on Linked is Explicit versus Original. Credit a large dependence on the negative wording only for at least 80 fewer active negative errors, at least twice the absolute difference from a noun change alone, at least 20 more complete eight-way groups, no more than eight newly wrong decisions with the edited words in the inactive role and no changes at all on unchanged prompts. Require the direction and at least 40 fewer active errors on the same contrast with "reply" held fixed. Report all six CHORUS decisions, including Together, at the same checkpoints. Treat the other variants as controls. None of this authorises a wording patch.
* One local CPU thread, no fitting, earlier seeds as available (1 first). Keep the test signals out of training. Limit each pass to an hour, 256 MiB per start, retain 17 GiB free. Reverse traversal and verify both receipts. Start from the existing frozen 52M writer and the same 7,047 trained weights for each decision. No sentence continuation, external input, desktop or charge. This cannot demonstrate success by the whole companion.

### Replay

Match the [CHORUS](CHORUS.md) environment and earlier start. Identical lines are evaluated once per direction and counted in each cell. The original CHORUS used batches of 24. Here 28 distinct messages share one calculation. Require identical earlier decisions and measure the maximum change in rounded log leads and margins on the original cells. All new calculations repeat exactly with the original grouping in reverse traversal.

    python -I -B speechmark_cases.py
    python -I -B test_speechmark.py
    python -I -B speechmark_run.py HOME exam 1
    python -I -B speechmark_run.py HOME repeat 1
    python -I -B speechmark_report.py HOME
    python -I -B speechmark_counts.py
