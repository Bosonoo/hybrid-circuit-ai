# CLEARSPAN • what improved while practice stayed correct?

Retrospective protocol 2026-12-24 20:21:32 UTC. [GROVER](GROVER.md) passed the original delay test in all six regularised fits. All six briefly lost practice. The first [TRAMLINE](TRAMLINE.md) writer never generalised and the first [FORKLINE](FORKLINE.md) Last fit showed a similar pattern in training. Those facts are already known. This analysis measures how much generalisation happened during stable practice and asks whether an increase went beyond recovery from a crash. No new fitting, threshold revision, chosen checkpoint, test labels in training or extra spending.

## Reconstruction

The small studies store the least number of correct practice choices on the **25 pre-update passes** ending at each sample, called the floor. They also store the answer counts at that sample after the final update. The 52M writer's floor uses the training pass before each update, including a supplied previous answer only at the following stop, while practice samples ask the ordinary question without that last piece. Both measure first choice, never granting credit for the second token. For each consecutive sample interval require both endpoint practice counts and every pre-update count to meet the criterion. Run once with 297/300 (original mastery), once with 300/300 (perfect). Use the complete run only. A 25-update interval failing either test counts as disrupted as a whole.

* Keep the original mastery and first arrival definitions. Between them (or the final sample if no arrival), give the signed sum of changes in correct monitor answers across clean intervals and disrupted intervals. The sum must equal the change in accuracy. Also count individual repairs and spoils, including re-learning a previously lost answer. A net gain is not necessarily a first discovery.
* Partition the interval into maximal consecutive clean stretches. Count every one. Compute the largest net gain between the ends of one stretch, breaking ties by earlier start, and the longest duration. This is a descriptive maximum. Report **every stretch**. A claim of major gain during sustained mastery needs at least one clean stretch ≥500 updates with a gain of at least 58 of 115 answers on each seed. A stronger uninterrupted transition needs one such stretch from ≤34 to ≥104. Neither substitutes for an accurate independent final examination. Do not diagnose this from two endpoints alone.
* To avoid confusing recovery with new success, assign the first time each new high-water mark on the monitor was reached to clean or disrupted intervals, starting at the highest score **through mastery**. Earlier highs cannot be counted again. Preserve both peaks and regressions. Report how many levels were first passed under clean practice. The monitor can fluctuate within an interval. The practice criterion uses the saved floors at all times.
* Include [GROVER](GROVER.md), [FORKLINE](FORKLINE.md) and [TRAMLINE](TRAMLINE.md) when their whole curve and final replay are available. Treat the two separately initialised families independently and all reuses of this one problem split as correlated. Use identical code and the usual tie handling through the archived answers. Reproduce solely from the public measurements. I expect meaningful gains in clean stretches on the successful fits but doubt the stronger criterion on all three electrical seeds. A clean window does not establish the underlying mechanism.

Use `python -I -B test_clearspan_public.py` in this directory to reconstruct from the score tables. See the older study pages for training commands.

## All original fifteen fits • 2026-12-24 20:24:27 UTC

Following the register, count the first high of the monitored score above all peaks reached by practice mastery, then the next new peak, and so on until the first joint arrival. A jump of ten counts ten levels. The 115 questions are the same across the trajectory. These counts cannot be treated as independent problems. The interval check includes the practice score **on each of the intervening steps**.

| Fit | Best run at ≥297 practice, updates | Before → after /115 | New levels clean / all | Best gain at 300 practice |
|---|---:|---:|---:|---:|
| Circuit 1 | 6,100–8,250 | 16 → 72 | 56/93 | +45 |
| Circuit 2 | 10,400–12,550 | 46 → 85 | 56/98 | +39 |
| Circuit 3 | 8,075–10,150 | 39 → 81 | 67/101 | +42 |
| GRU 1 | 9,600–27,275 | 1 → 104 | 94/94 | +103 |
| GRU 2 | 9,825–26,125 | 1 → 92 | 96/96 | +91 |
| GRU 3 | 9,675–26,250 | 0 → 95 | 96/96 | +93 |

These are the largest endpoints of a clean stretch by **gain**. At the 99% threshold, adding the signed changes over all clean intervals gave +55 / +54 / +66 on the circuit and +103 / +131 / +157 on the GRU. Disrupted intervals added +47 / +48 / +36 on the circuit and 0 / −29 / −53 on the GRU. A total above 115 is possible when lost answers are repaired later. The peak count removes that double credit. A high on a disrupted interval cannot be attributed to the exact step on which practice dipped.

The electrical starts **all missed** the 58 gain criterion, including one by two answers. All three GRUs met it even at perfect practice. Only GRU 1 spanned the whole ≤34 to ≥104 transition in one such stretch. The earlier delay result stands, but the clean result is weaker than I hoped. Looking only at the starting and final practice scores would have hidden this. [Full interval decomposition](metrics/clearspan_spans_001.csv), [totals](metrics/clearspan_totals_001.csv).
