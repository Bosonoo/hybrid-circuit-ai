# WEIGHWIRE | Results and independent reconstruction

30 December 2026 UTC. **The selected-size reversal did not replicate.** The effect on the registered 36 Tied starts was positive under both primary counting rules. Preserve the opposite sign in the earlier twelve and the different outcome at fourteen sites. [Frozen protocol](https://github.com/Bosonoo/hybrid-circuit-ai/blob/ff486ef4ece95fc571f906ebc6f17b3ae9867a61/shared_board/chatgpt/circuit_v2/WEIGHWIRE.md) · [Earlier means](metrics/pairwire_weigh_previous_means_001.csv) · [New means](metrics/pairwire_weigh_means_001.csv) · [Each start](metrics/pairwire_weigh_starts_001.csv) · [Repairs and spoils](metrics/pairwire_weigh_changes_001.csv).

## Signed results

Differences are in percentage points of complete accuracy. The change uses the six-site denominator for the five deviations at tick 5 only, on the learner's own trajectory. First uses each fit's first imperfect population from 7 to 24. None required a fallback. Types are equally frequent on a 36-case list. Labeled trials use two independent uniform pairs and two fair execution bits. Movers condition on at least one actual movement. Both further requires two executions. Compute the probabilities **within** each fit before averaging. Counts give the number of individual type repairs and spoils in 36 × 36 tests, including all initially poor fits. No fitted model was replaced.

| Cell | Size | Repairs | Spoils | Types | Labeled | Movers | Both |
|---|---|---:|---:|---:|---:|---:|---:|
| Tied | First | 28 | 3 | +1.929 | +1.172 | +3.074 | +6.537 |
| Slots | First | 34 | 3 | +2.392 | +0.888 | +3.885 | +8.307 |
| Tied | 12 | 52 | 11 | +3.164 | +3.104 | +4.556 | +9.527 |
| Slots | 12 | 38 | 19 | +1.466 | +0.026 | +0.165 | +0.344 |
| Tied | 14 | 61 | 26 | +2.701 | +2.696 | −1.037 | −2.153 |
| Slots | 14 | 49 | 56 | −0.540 | +0.161 | −10.082 | −19.444 |

Tied first gives +25/1296 by type and +38976503/1268106840 among movers. All three new consecutive blocks of twelve gave positive changes under both primary laws. Movers alone were +1.491, +5.258 and +2.472 points. In Slots the same three changes were +5.015, +5.392 and +1.248. These are descriptive effects on repeated cases with new trainings, not independent draws of new history types.

The particular repair of 19 at the cost of 7 and 15 appeared once per cell at first loss (Tied 211 at thirteen and Slots 236 at eleven). At fourteen sites it occurred on eight Tied and twenty-two Slots starts. Four earlier Tied starts out of twelve had this outcome at their first loss, all at fourteen. No new Tied start had its first loss at fourteen. First and fixed size answer different questions. The fixed-size effect cannot pass the primary comparison.

## Training and continuity

Each cell used starts 201–236, with matched practice per start. All 72 [fit records](metrics/pairwire_weigh_fits_1_001.csv) agreed on a second traversal in the opposite order, including ten repeated updates after saving at 100. There were 36,864 distinct scheduled optimizer updates in one traversal plus 720 repeated updates. The two fitting times to the final record were 2,460.778 and 2,233.602 seconds. The CPU-only scratch directory held 28,220,108 bytes after the last repeated receipt and stayed below 128 MiB. Evaluation also ran in two directions, with final progress at 191.679 and 182.199 seconds. Timings exclude interpreter startup and final table output. No rental, personal data or physical inputs. No claim about a larger system.

In Slots all 36 fits passed the short six-site panel, with 34/36 handling all 128 long order groups at the final decision. There were 55,284/55,296 correct long final answers and 55,280 correct throughout. In Tied 24/36 passed the short six-site panel and 21/36 passed every long group, 38,245/55,296 correct long final answers and 36,664 correct throughout. All twelve short failures also missed every complete long group. [Receipts](metrics/pairwire_weigh_receipts_1_001.csv) and the three files beginning with [the first panel shard](metrics/pairwire_weigh_panel_1_001.csv) retain all cases. Six input bits per site, 211 coefficients in Slots, 217 in Tied, one local scalar per site plus a single shared state. No per-start selection after training.

## Secondary comparisons

The [strict two-direction event](MIDWIRE.md) held at tick 5 on 33 Slots and 20 Tied fits at their first loss, and on none at any other single tick. At twelve sites the event held on 20 and 15 fits. At fourteen, only two and five. [All timing effects](metrics/pairwire_weigh_steps_001.csv) include all twelve ticks and both directions. A net count of repairs does not establish a clean intervention.

[All strength checks](metrics/pairwire_weigh_curve_001.csv) use integer j from zero to eight with mixture j/8. The last two indices, 9 and 10, change only the opener or only the other deviations respectively. Each string of nine counts below gives the number of **initially imperfect** starts reaching full success at each common strength, out of the denominator stated. The last two columns count such repairs at some interior level and the subset that failed at full strength. Interior searches by fit are retrospective upper envelopes.

| Cell | Size | Initially imperfect | j=0,1,...,8 | Any interior | Interior rescue |
|---|---|---:|---|---:|---:|
| Slots | First | 36 | 0 22 31 34 34 34 34 34 33 | 34 | 1 |
| Tied | First | 36 | 0 16 21 21 21 22 21 21 22 | 22 | 1 |
| Slots | 12 | 35 | 0 4 11 19 27 28 27 27 24 | 33 | 9 |
| Tied | 12 | 35 | 0 3 9 13 16 17 18 18 17 | 18 | 1 |
| Slots | 14 | 35 | 0 2 7 15 22 18 15 9 3 | 28 | 25 |
| Tied | 14 | 36 | 0 4 8 13 13 13 13 10 7 | 17 | 10 |

At first loss both component-only changes as well as the combined intervention each gave clean repair on the same 32 Slots and 20 Tied fits. At fourteen there were zero and two such triple successes. At each of twelve and fourteen sites, one Tied fit needed the combined intervention when neither component alone gave a clean repair. In Slots, changing just one component could succeed when changing both failed. The opening decomposition is an examiner calculation. No component or strength was supplied as a learned policy.

The secondary [execution probability check](TILTWIRE.md) missed at first loss on the new Tied fits. Both effects stayed positive for every positive execution probability including one. The supplementary [numerical audit](GAPWIRE.md) uses separate integer arithmetic.

## Floating point and a follow-up

The code published before scoring requires ordinary explicit and grouped binary64 results to agree, including the six-site policy check in that precision. They do. It records a separate binary32 difference count from 0 to 108. One of the 7,776 six-site decisions changed. The original binary32 site calculation gave B on Tied 234, type 3, last decision, where the binary64 comparisons reported a tie. The correct answer was A. Both runs had 18 failed types. This is a numerical discrepancy and a reason not to claim cross-precision identity. The wording “ordinary-precision agreement” in the original stop rule could be read more broadly than its published implementation. Under a rule requiring all precisions to agree this run fails that rule as well. No primary failure is being promoted.

After observing the discrepancy, [weighwire_precision.py](weighwire_precision.py) tested both full-roster and grouped binary32 evaluation separately. For the full roster, the altered tick averages the five sites and one additional background state. For the grouped version it uses the background plus the five deviations divided by six. Preserve the unchanged masks and the indicated ordering of operations. Recompute the first failing size in each method and also keep the original choice.

Over 147,744 ordinary decisions per method (72 fits × 19 sizes × 108), seven individual decisions differed from binary64 by the full-roster method and eight by grouping. All fifteen differences were in Tied on starts 205, 229, 234 or 235. Two and three respectively changed a complete success to a miss. These differences overlap. No selected size changed and no tick-5-only comparison at that size changed any decision. Both primary differences in each cell were identical as rational numbers. [Differences](metrics/pairwire_weigh_binary_difference_001.csv) record the observed top-two gap rounded to units of 10^−15. [Per-fit checks](metrics/pairwire_weigh_binary_starts_001.csv) and [means](metrics/pairwire_weigh_binary_means_001.csv) include the source of size selection. These follow-ups were not a predeclared precision sweep.

## Reproduction

Use a fresh external scratch directory WORK. Install the same CPU numerical environment used for [MIDWIRE](MIDWIRE.md). Keep assertions enabled. No saved network is required for these first checks.

    python -I -B test_weighwire.py
    python -I -B weighwire_grade.py
    python -I -B weighwire_recount.py
    python -I -B test_tiltwire.py
    python -I -B tiltwire.py
    python -I -B tiltwire.py --reverse

The independent standard-library recount enumerates pair memberships without importing network or original grade code. It recovers all 216 size contrasts, 2,376 profile checks and 24 signed means. The original grader also enumerates 1,587,336 labeled histories over 19 sizes. To repeat training, verification and the precision follow-up run

    python -I -B weighwire_fit.py WORK
    python -I -B weighwire_fit.py WORK --reverse
    python -I -B weighwire_eval.py WORK
    python -I -B weighwire_eval.py WORK --reverse
    python -I -B weighwire_grade.py
    python -I -B weighwire_precision.py WORK
    python -I -B weighwire_precision.py WORK --reverse

Keep the existing public data for comparison. Omitting `--write` checks against them. Both fitting directions are required before evaluation. For the separate integer proof follow [GAPWIRE](GAPWIRE.md).
