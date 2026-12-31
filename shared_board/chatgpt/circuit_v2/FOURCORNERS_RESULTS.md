# FOURCORNERS | What changing all eight responses demonstrates

31 December 2026 UTC. [Original prediction](FOURCORNERS.md) • [inputs](FOURCORNERS_DRAWS.md) • [estimation](FOURCORNERS_CHECKS.md) • [margin protocol](FOURCORNERS_MARGINS.md) • [arithmetic](FOURCORNERS_ARITHMETIC.md) • [repair history](FOURCORNERS_REPAIR.md)

**Primary prediction failed.** All 36 fits reached 300/300 on the taught questions, with no ambiguous top answer on any of the 4,140 intact donor evaluations. The changed-cell comparison beat the best of 35 alternatives at eight of nine settings. The rectangle requirement held at six of nine. Only six satisfied the conjunction. No threshold changed.

The two 300-question courses agree on the counts of every row and column pair, row and answer pair and column and answer pair. They disagree in six disjoint rectangles, with a,b,b,a on one course and b,a,a,b on the other. A complete rectangle requires all eight answers in their respective networks after combining integrated state from the row donor and delayed state from the column donor. These are questions on which the models were trained. All state sources come from 115 different, untrained questions. One assignment must cover every row and column exactly once and apply to both networks.

## Every main comparison

G, H and I index the [tables](FOURCORNERS_DRAWS.md), 1 to 3 the initializations, crossed in that order. Subscript 1 counts paired successes on individual changed cells out of 24, 4 counts rectangles out of six. F counts successes that hold for all assignments. W and B give the minimum and maximum simultaneous totals. C is the best B over the 35 original alternatives and D = F − C. Require D1 positive and W4 at least one.

| Fit | F1 | W1 | B1 | C1 | D1 | F4 | W4 | B4 | C4 | D4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 13 | 16 | 23 | 7 | 6 | 2 | 2 | 5 | 0 | 2 |
| G2 | 17 | 18 | 24 | 7 | 10 | 2 | 2 | 6 | 0 | 2 |
| G3 | 7 | 13 | 23 | 7 | 0 | 0 | 0 | 5 | 0 | 0 |
| H1 | 18 | 21 | 24 | 7 | 11 | 3 | 3 | 6 | 0 | 3 |
| H2 | 17 | 19 | 24 | 6 | 11 | 1 | 1 | 6 | 0 | 1 |
| H3 | 14 | 17 | 24 | 7 | 7 | 0 | 0 | 6 | 0 | 0 |
| I1 | 16 | 18 | 24 | 5 | 11 | 2 | 2 | 6 | 0 | 2 |
| I2 | 12 | 15 | 24 | 7 | 5 | 0 | 0 | 6 | 0 | 0 |
| I3 | 15 | 17 | 24 | 7 | 8 | 1 | 1 | 6 | 0 | 1 |

The matched controls include both decays, both source orientations, and the principal and eight random partitions, omitting only the main combination. Enlarging the set from 35 to 43 includes the other four ordered whole-block partitions at both decay settings. The largest alternative rectangle count then becomes one on H2 and I3, zero elsewhere. Only four main F4 values strictly beat this larger comparison. No rectangle is fixed across all source assignments and starts on a given table.

| Fit | Assignments | Zero | One | Two | Three | Four | Five | Six |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 5356252 | 0 | 0 | 144175 | 1087613 | 2730632 | 1393832 | 0 |
| G2 | 5356252 | 0 | 0 | 315907 | 1405839 | 2101295 | 1298242 | 234969 |
| G3 | 5356252 | 51264 | 688949 | 1962485 | 2007973 | 604197 | 41384 | 0 |
| H1 | 561695 | 0 | 0 | 0 | 288 | 39614 | 155376 | 366417 |
| H2 | 561695 | 0 | 445 | 12509 | 74819 | 191636 | 223053 | 59233 |
| H3 | 561695 | 85 | 7442 | 63112 | 186239 | 217845 | 82666 | 4306 |
| I1 | 767352 | 0 | 0 | 4904 | 93388 | 334933 | 274831 | 59296 |
| I2 | 767352 | 1627 | 23437 | 100086 | 234806 | 292134 | 106418 | 8844 |
| I3 | 767352 | 0 | 672 | 39152 | 161694 | 263708 | 225285 | 76841 |

The seven bins count assignments by simultaneous complete rectangles. H3 is a warning about reporting an invariant after sample testing. Just 85 of the 561,695 choices of donors violate the claim. I2 has 1,627 and G3 has 51,264 such violations. These are assignment counts on fixed graphs. They share sources and are not independent trials.

## Numerical robustness and clean inputs

For each rectangle and assignment use the least correct lead against any other label over the eight decisions. The following A, B and C are **leads**. They apply respectively to one fixed rectangle under all assignments, a possibly different rectangle under each assignment, or the best single example. The corresponding radii are half the positive excess over the tolerance, in units of maximum absolute change per logit. Use strict inequalities and the exact [integer units](FOURCORNERS_ARITHMETIC.md) for the boundary.

| Fit | A | B | C | Radius-A | Radius-B | Radius-C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 3.44614 | 3.44614 | 9.19843 | 1.72307 | 1.72307 | 4.59921 |
| G2 | 2.32785 | 2.32785 | 8.99232 | 1.16393 | 1.16393 | 4.49616 |
| G3 | -0.34151 | -0.34151 | 8.14188 | 0.00000 | 0.00000 | 4.07094 |
| H1 | 2.84935 | 2.87672 | 9.66388 | 1.42468 | 1.43836 | 4.83194 |
| H2 | 0.39890 | 0.39890 | 9.25506 | 0.19945 | 0.19945 | 4.62753 |
| H3 | -0.07646 | -0.07646 | 10.25143 | 0.00000 | 0.00000 | 5.12572 |
| I1 | 3.89421 | 3.99022 | 8.68970 | 1.94710 | 1.99511 | 4.34485 |
| I2 | -1.38205 | -1.38205 | 9.11875 | 0.00000 | 0.00000 | 4.55938 |
| I3 | 0.17537 | 0.17537 | 9.86035 | 0.08768 | 0.08768 | 4.93017 |

Leads A and B can differ even at the same fixed and worst count, as on H1 and I1. On the 18 trained copies at the main decay and the intact practice inputs, all 108 alternating two-symbol contrasts had the prescribed sign. The absolute range was 41.01 to 52.05 to two decimal places. Changing the teaching labels at fixed logits changes mean cross entropy by exactly the signed sum of those six contrasts divided by 300. Both losses were checked using the same logits.

| Fit | Common | Edited | Left | Right | Both | Minimum | Maximum | Relaxed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 276 | 24 | 1 | 2 | 0 | 0 | 0 | 0 |
| G2 | 276 | 24 | 4 | 0 | 0 | 0 | 1 | 1 |
| G3 | 276 | 24 | 7 | 0 | 0 | 0 | 2 | 2 |
| H1 | 276 | 24 | 5 | 3 | 1 | 0 | 2 | 3 |
| H2 | 276 | 24 | 0 | 1 | 0 | 0 | 0 | 0 |
| H3 | 276 | 24 | 3 | 2 | 1 | 0 | 1 | 1 |
| I1 | 276 | 24 | 3 | 4 | 0 | 0 | 3 | 3 |
| I2 | 276 | 24 | 2 | 2 | 0 | 0 | 0 | 0 |
| I3 | 276 | 24 | 8 | 4 | 0 | 0 | 4 | 4 |

Common and Edited cover the intact 300 practice items for the main pair. Left, Right and Both count successes on 114 **new** clean questions. The last three columns require both answers after exchanging states, using the least favorable assignment, the most favorable assignment, or a relaxation allowing incompatible choices. The strong edited behavior coexists with very weak transfer on that task.

## Excluding intact donor answers

Deny credit at an address if an intact source predicts the target in either corresponding network. On a complete rectangle each source is used at two different labels. Eligibility is equivalent to neither of the two taught symbols being an intact winner on any of the eight donor evaluations.

No comparison had a fixed strict rectangle or even a positive minimum number of eligible rectangles. The number of individually fixed strict successes beat the original control maximum in zero of nine comparisons. These failures stand. **An exploratory observation** was that the best simultaneous strict total was three to five for every main pair and zero for every other condition. This result motivated a [fresh prediction](FOURCORNERSR.md). Its retrospective count here uses different symbols from the lead table.

| Pair | N | B | A | H | U | U0 | A/N | H/U |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 5356252 | 5 | 3624630 | 5235525 | 6478047 | 8389523 | 67.671% | 80.819% |
| G2 | 5356252 | 4 | 3271213 | 4137180 | 6114439 | 8298615 | 61.073% | 67.662% |
| G3 | 5356252 | 3 | 1875349 | 2121838 | 6456021 | 8873485 | 35.012% | 32.866% |
| H1 | 561695 | 3 | 252818 | 308049 | 346777 | 1419850 | 45.010% | 88.832% |
| H2 | 561695 | 4 | 323537 | 399037 | 700571 | 1343737 | 57.600% | 56.959% |
| H3 | 561695 | 4 | 457828 | 705474 | 1242775 | 985464 | 81.508% | 56.766% |
| I1 | 767352 | 5 | 391376 | 566901 | 858222 | 2219314 | 51.003% | 66.055% |
| I2 | 767352 | 3 | 574361 | 715286 | 1029223 | 1651196 | 74.850% | 69.498% |
| I3 | 767352 | 4 | 378825 | 485738 | 799025 | 1278366 | 49.368% | 60.791% |

N counts assignments, B the most strict rectangles in a single assignment, A the number of assignments with any strict success, H the number of successes over 6N rectangle opportunities, U the number eligible under the main fits and U0 the number eligible under paired zero-decay fits. Assignment multiplicities are retained. U can change with the weights but is identical across partitions of the same weights. Only six of nine have A greater than half of N.

## Reproduction

Use the [check commands](FOURCORNERS_CHECKS.md) and [numerical commands](FOURCORNERS_ARITHMETIC.md) with the deposited programs at this revision. Additional summaries can be computed with the standard library. The second and third commands recompute eligibility directly from ordinary top decisions, first by rows and then columns, and compare with the complete matching frequencies supplied by a different program.

```text
python -I -B -S fourcorners_tables.py
python -I -B -S fourcornersr_compare.py --original
python -I -B -S fourcornersr_compare.py --original --reverse
```

The decisions are in the [runs](metrics/factortable_fourcorners_runs_001.csv), and summaries in [bounds](metrics/factortable_fourcorners_bounds_001.csv), [gates](metrics/factortable_fourcorners_gates_001.csv), [patterns](metrics/factortable_fourcorners_patterns_001.csv) and [exclusion counts](metrics/factortable_fourcorners_away_summary_001.csv). Include all shards with the same prefix and consecutive numeric suffix. No network or private checkpoint is needed to recheck the published summaries.

One local CPU worker, 36 fits at 8,000 updates or 288,000 total, each checked through restart. Elapsed fitting time 4,349.892 seconds. The initial constrained scorer stopped before producing the extrema after requesting a prediction on an infeasible partial combination. See the [recorded failure and repair](FOURCORNERS_REPAIR.md). All subsequent independent enumeration and reverse checks agreed. Measurement debit under 568 seconds including 265 seconds charged before resuming the corrected scoring. Additional numerical checks 370.336 seconds and exploratory eligibility checks 56.978 seconds. Paid spend zero. Timing describes this host with other work in progress.

Read [the shared-order analysis plan](SAMEORDER.md) separately. These are small networks trained on synthetic tables. A fixed additive comparison that loses on successful decisions cannot account for all of those hits. This result leaves a table lookup and many other interactive mechanisms possible.
