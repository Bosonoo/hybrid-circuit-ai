# Did a polite ending make the reader forget a change?

[Register and outcome](LEDGER.md) · [Messages](lastclause_cases.py) · [Reader and examiner](lastclause_scores.py) · [Checks](test_lastclause.py) · [Totals](metrics/lastclause_summary.csv) · [Paired drives](metrics/lastclause_trials.csv)

[GLANCEBACK](GLANCEBACK.md) could put the right old name back after a real change. A signed contact decides whether the saved page is out of date. Here we ask if checking that contact earlier in the same message would help. The first attempted study name was occupied. The exclusive write stopped before changing the old study. LASTCLAUSE is the registered replacement.

## Controlled replay

Rebuild the existing deterministic ordered contact from its original 480 labelled practice lines. The seven checked fits use the same weights and vocabulary. They supply one comparison. Twelve new language contrasts and eight names give 96 opposing pairs. Half have the same words after case and punctuation removal. Require both decisions at the strict zero threshold for each ending, then all four endings per pair. Identical wording templates recur. Report 24 ordinary lines, a cancellation appended to each real change and the old physical study's long and short prompts separately. This is a message-level diagnostic. The hand, page and final answer are outside this replay.

|When to check|Pairs on bare form /96|All four /96|Same words /48|False warnings /384|Revoked changes still flagged /96|
|---|---:|---:|---:|---:|---:|
|End of message|16|8|0|32|75|
|Maximum at sentence ends|17|16|0|112|75|
|Same count evenly spaced|24|20|4|49|75|
|Maximum at every piece|17|16|0|140|75|
|Examiner removes the suffix|16|16|5|36|75|

A neutral ending did switch off 24 previously detected changes in 288 extensions. Taking the maximum across sentences stopped those losses but raised false alarms by 80. It also missed the original long correction contrast. I expected sentence boundaries to beat the matched sampling rule and expected more failures on revoked changes. Both predictions were wrong.

The test required at least 72 stable pairs, 12 more than message end, eight more than equally spaced checks, no more than two idle warnings, no more revoked-change errors and success on the old long prompt. Failed. [TURNVOTE](TURNVOTE.md) tests learning to distinguish a final decision from discussion instead.

## Replay on the public numeric fixture

Run in this directory with Python and NumPy. The numeric fixture contains only generated messages. The vocabulary digest and the original course lock must agree.

```powershell
& $py -I -B test_lastclause.py --public
& $py -I -B lastclause_scores.py
```

With the exact private practice tokenizer installed, `lastclause_scores.py --build` also checks the synthetic encoding. No new network fit, paid resources or desktop access.
