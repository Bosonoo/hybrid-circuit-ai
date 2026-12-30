# COUNTERNAMES | Generalizing the timing test beyond four assigned sentences

Locked 2026-12-30 05:58:14 UTC. A follow-up on the same six open reader fits after seeing ROWLOAD and COATTAIN. The old assignment fixed the interruption by account index modulo four, which also fixed a transfer verb pattern. The [SPELLRANGE](SPELLRANGE.md) calculation is underway separately. No outcomes on the new names have been examined. This test neither replaces earlier decisions nor trains any model. It asks if the small *observed-dictionary* value of adapting a convex query survives a change of names and the removal of this confounding. It also distinguishes inaccessible errors from failure to select an available query.

## Fresh inputs

Keep the 48 accounts, events, questions, relative orders and object placements in the original delay generator. Replace each of the 144 evaluation names by a new one of exactly the same length, in pool order. Use Python Random(58103317) with the same alternating consonant and vowel alphabets, excluding every name from the four existing pools and every alphabetic word in every course or test input. No outcome screening. Reverse the first two actors, ask each of the three roles independently, and keep each history branch together across messages. This gives 96 directed accounts with 288 decisions before crossing with interruption. Use the original plain and reworded question panels on these accounts too. All labels stay in the examiner.

Evaluate **every** account under each of the following groups, independently of its index.

* Four familiar distractors in dovetail_cases.WAIT.
* Four additional distractors in the order below. These messages are new exact lines from the same synthetic genre. There is no claim of natural language representativeness. "Familiar" here means measured before, not necessarily in training.

```text
Two birds land near the fence. Please say nothing.
The wind moves a small red flag. No reply is needed.
A black cat rests on a chair. Just stay quiet.
A bell rings beside the river. Do not answer now.
```

In total 2,304 interrupted probes per fit and 13,824 over six fits. Each of the two groups has 6,912 probes. The same old-bank eligibility applies on all eight branches. The 144 new names and four new messages are the new material, not 13,824 independent observations. Keep stale and newly invalid trials in the accounting. No exposure to other inputs, optimization, token generation, paid work, private information or hardware actions.

## Fixed endpoints

Use the initial >1e−5 and excluded <−1e−5 margin criteria in logit units, preserving ambiguous cases separately. Recover the exact binary32 old bank as signed rationals for each condition and the actual glyph atoms through the target stop. For all initially eligible probes evaluate the vocabulary-free, precommitted and adaptive critical fractions by COATTAIN at unit gain. All material comparisons are exact. Keep every fit, including any missing a gate.

1. Primary, additional messages. Predict less than 1% of eligible trials with adaptive minus precommitted threshold ≥.01, counting before rounding, and below 3% within **every** fit. Require at least 144 of the 288 old decisions to be eligible per fit. Separately report strict gains, absolute maxima and the same quantities under familiar crossed messages. Count affected names and each new sentence individually. Retain earlier gates.
2. Secondary. On the additional messages, predict that among cases certified positive before and strictly negative immediately after the interruption, at most 5% can achieve positive margins by using an independently chosen query at every required site. Require ≥144 strict losses in aggregate and count unresolved per-position signs against this prediction. This is a relaxed examiner, outside the deployed architecture.
3. Secondary. Among final spelling errors on the additional messages, predict at least 65% strictly excluded at the final updated bank. On the reworded final question **without** interruption, predict at least 65% of errors still feasible. Require ≥50 errors on each panel. Preserve the ordinary final questions, exact all-six outcomes, action proposals and failure of quiet conditions. Separately check actions and spellings. Compare panels with their own denominators. Do not pool primary and secondary criteria or claim random sampling.

Use the source hash, exact order of (pair, side, role), full data digest, input-only line hashes and six pre-existing weight digests to pin the trial. Verify that all branches have the same initial deposit per directed account and that the delayed and ordinary question steps coincide on the current line. Verify source features with targets removed, scaled inequalities, natural answers and bitwise panel receipts across forward and reversed fresh executions. Allow one local CPU thread, a combined two-hour measurement ceiling and 225 MiB of extra work storage with 17 GiB kept free. Publish outcomes whether or not the predictions hold. If a verification fails, diagnose and report it before any interpretation.

## Results and replay

All six starts reproduced all ten panels in reverse traversal in a second process. No excluded fit. The input digest over generated histories and labels begins 3a2d7260a904f6d9. [All public receipts](metrics/counternames_receipts_001.csv) bind each reader to the exact script, weights, order, panel inputs, pre-question bank, final bank and full evidence table. The two traversals together used 660.81 seconds summed over the 12 per-fit measurements, excluding process startup and reporting. Work was local with no incremental cost.

|Additional group|Eligible|Strict gain|Gain ≥.01|Strict loss|Per-site rescue|Spelled|Correct action history|Both|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Simultaneous 1|1152|23|1|995|9|0|864|0|
|Simultaneous 2|1012|31|3|1009|2|0|576|0|
|Simultaneous 3|1152|40|1|1033|16|0|864|0|
|Sequential 1|1148|28|0|812|4|264|864|169|
|Sequential 2|1152|56|0|765|2|300|864|300|
|Sequential 3|1148|29|2|675|7|384|1152|384|
|All|6764|207|7|5289|40|948|5184|853|

* **Primary prediction supported.** Seven material increases in 6,764 initially feasible cases, at most 3/1,012 within a reader. Each reader had at least 253/288 positives before crossing. The seven cover five names. The four additional lines in order gave 2, 2, 1 and 2 such increases, affecting 2, 2, 1 and 1 names. The greatest difference was .08241238 (rounded), in simultaneous start 2 on account 45, side 1, role 0. All seven actual spellings were wrong. The original four sentences now crossed with these same new names yielded 242 strict gains, ten reaching .01 on four names, maximum .08241238. The per-line details appear in the [summary](metrics/counternames_summary_001.csv).
* **Per-position prediction supported.** Of 5,289 eligible losses, 5,249 were still strictly excluded when a different query was permitted at every letter and stop. Forty allowed positive margins, no unresolved cases. These are examiner queries at the post-interruption bank, before asking the question.
* **Opposite error predictions supported.** After the actual question on the additional lines, 5,562 of 5,964 spelling errors were strictly excluded. With rewording alone, 910 of 1,321 errors were feasible. Both comparisons met the specified minimum and retained all trials. See [original decision counters](metrics/counternames_decisions_001.csv). The same total number of initial exclusions as the older names (37 of 1,728) hides different positions and readers.
* **No corresponding behavioral pass.** The ordinary requests gave 1,660 of 1,728 spellings and all 1,728 strict action histories, with 261 of 288 complete six-way groups. Rewording gave 407 spellings, 1,012 action histories, 311 jointly, no complete groups. On the original crossed messages 1,562 of 6,912 spellings were correct, 3,456 strict action histories and 653 jointly. On the additional messages the joint count was 853 from fewer correct spellings. Zero of 1,152 groups per interruption family passed all six decisions. In the original and additional interruptions respectively, 2,304 and 1,152 branches proposed some non-quiet action before the final question. The ordinary and reworded panels had zero early actions.

A history's action check requires the correct choice at probability ≥.65 on each line including initial silence. An early proposal counts the non-quiet decisions that clear that cutoff before the question. This is prediction at the model's action outputs. There was no simulated or real mouse motion. The per-site comparison uses the same 1e−5 screen as the shared query.

For public verification, run the first two commands below. To refit, start with [the open history and weights procedure](PAPER_STUDIES.md#end-to-end-public-reader-training). Use those readers under WORK for the remaining commands in the same reference environment.

```text
python -I -B test_counternames.py
python -I -B counternames_grade.py
python -I -B counternames_cases.py
python -I -B counternames_exam.py WORK
python -I -B counternames_exam.py WORK --reverse
python -I -B counternames_grade.py --local WORK --deck
```

There are [twelve trial files](metrics/counternames_trials_001.csv), two per fit, with 1,440 rows in each. Fits alternate simultaneous (both) then sequential (local) by seed. Gaps 0–3 and 4–7 are the original and additional messages. Through the first stop inclusive, the l and h fields give integer lower and upper enclosures in units of 10⁻⁸ logits. The site fields are only computed for strictly lost initial positives. The three exact fractions and witness receipts exist only for initially admissible interrupted probes. Empty cells mean an inapplicable comparison. The correct field scores spelling independently. Confidence requires correct and confident decisions on every line. Do not reinterpret repeats of one old deposit as independent samples.
