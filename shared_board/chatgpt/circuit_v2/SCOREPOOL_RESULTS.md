# SCOREPOOL | Eight decisions that no monotone pool of the intact scores can reproduce

31 December 2026 UTC. [Prediction during fitting](SCOREPOOL.md) • [verification and commands](SCOREPOOL_CHECKS.md) • [earlier development results](SCOREPOOL_DEVELOPMENT.md) • [fresh fits](FOURCORNERSR_RESULTS.md)

The secondary prediction passed in all nine J–L comparisons. Each had a complete two-by-two rectangle in which the two intact sources rank a common rival at least as high as the taught answer in every decision. Nevertheless all eight exchanged answers win. The rival can differ between decisions. The fraction of assignments with at least one such rectangle ranged from 2.84% to 51.88%. The main conditions all exceeded the strongest matching alternative for the number of successful assignments. Practice was perfect and the original source winners were unambiguous.

The strongest alternative was positive in J2, with split cut1 at the same decay. It succeeded on 332 of 683,844 assignments. The main condition succeeded on 354,799 with the same 441,270 eligible occurrences. Every eligible occurrence in J2 and K1 succeeded in the main condition, yet the rates of finding at least one were 51.88% and 6.74% respectively. The restricted opportunity count matters. There were no zero-opportunity conditions among the 396 fresh or 396 development comparisons. The smallest eligible total was 25,890 on J–L.

## When even a shared second choice is insufficient

| Fit | N | B8 | A8 | Best | H8 | U8 | Rate | Conditional |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| J1 | 683844 | 4 | 259068 | 0 | 298020 | 549995 | 37.88 | 54.19 |
| J2 | 683844 | 4 | 354799 | 332 | 441270 | 441270 | 51.88 | 100.00 |
| J3 | 683844 | 4 | 138664 | 0 | 152793 | 509782 | 20.28 | 29.97 |
| K1 | 384180 | 1 | 25890 | 0 | 25890 | 25890 | 6.74 | 100.00 |
| K2 | 384180 | 2 | 10922 | 0 | 11376 | 37248 | 2.84 | 30.54 |
| K3 | 384180 | 2 | 109402 | 0 | 118741 | 156328 | 28.48 | 75.96 |
| L1 | 695517 | 2 | 161496 | 0 | 163420 | 267023 | 23.22 | 61.20 |
| L2 | 695517 | 3 | 165652 | 0 | 180121 | 347211 | 23.82 | 51.88 |
| L3 | 695517 | 2 | 106956 | 0 | 114968 | 162814 | 15.38 | 70.61 |

Each line is a paired fit. N is the number of common donor assignments. An opportunity is one rectangle in one assignment. U8 counts those where the required answer is weakly dominated by some other symbol on both intact sources at every one of the eight decisions. H8 counts the subset where all eight exchanged answers are nevertheless correct. B8 is the best simultaneous total. A8 counts assignments exhibiting at least one such complete rectangle. Best is the maximum A8 of the 43 alternatives. Rate is 100 A8/N and Conditional is 100 H8/U8.

These are exact assignment frequencies with shared sources and repeated local combinations. They do not estimate field performance or give independent neural sample sizes. The main condition supplies one network's own integrated variables from a source with the requested row and its delays from a source with the requested column. The two networks use identical source indices and the same split at decay 0.2. Each network has 22,144 trainable parameters.

## Which outputs does this exclude?

| Fit | Complete | Some | Individuals | Denominator | Percent |
| --- | ---: | ---: | ---: | ---: | ---: |
| J1 | 2700521 | 2700521 | 16237727 | 21604168 | 75.16 |
| J2 | 2776006 | 2776006 | 17276203 | 22208048 | 77.79 |
| J3 | 2181124 | 2181124 | 12780923 | 17448992 | 73.25 |
| K1 | 1825072 | 1825072 | 9758525 | 14600576 | 66.84 |
| K2 | 1264548 | 1264548 | 6761585 | 10116384 | 66.84 |
| K3 | 1372229 | 1372229 | 8469574 | 10977832 | 77.15 |
| L1 | 2306156 | 2306156 | 12660577 | 18449248 | 68.62 |
| L2 | 2247102 | 2247102 | 12808777 | 17976816 | 71.25 |
| L3 | 3186081 | 3186081 | 17442365 | 25488648 | 68.43 |

Complete counts all complete rectangles before any score exclusion. Some counts the occurrences in which at least one of the eight decisions excludes the examiner. Individuals counts all such decisions, with eight times Complete as the denominator. The success criterion remains all eight correct exchanged decisions. Read the full histograms, including zero and low counts, alongside these summaries.

| Fit | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| J1 | 0 | 0 | 7794 | 39194 | 270984 | 592744 | 769754 | 722031 | 298020 |
| J2 | 0 | 0 | 3823 | 73115 | 228306 | 445731 | 709154 | 874607 | 441270 |
| J3 | 0 | 0 | 0 | 33533 | 231270 | 587481 | 636834 | 539213 | 152793 |
| K1 | 0 | 0 | 10498 | 184120 | 292451 | 405208 | 566130 | 340775 | 25890 |
| K2 | 0 | 0 | 0 | 32653 | 223258 | 437269 | 426703 | 133289 | 11376 |
| K3 | 0 | 0 | 976 | 9311 | 49689 | 296070 | 471439 | 426003 | 118741 |
| L1 | 0 | 0 | 0 | 176487 | 430459 | 540185 | 568240 | 427365 | 163420 |
| L2 | 0 | 0 | 11799 | 58992 | 266040 | 643537 | 720901 | 365712 | 180121 |
| L3 | 0 | 111 | 3356 | 107616 | 572082 | 905541 | 999932 | 482475 | 114968 |

For each original intact decision a unique maximum requires the ordinary tolerance. To test impossibility at the target, compare the two intact score vectors with a common rival. Requiring both leads for that rival to exceed the tolerance makes a narrower certificate. The stricter counts follow. Met always gives the original prediction at the exact threshold.

| Fit | N | RB8 | RA8 | Alternative | RH8 | RU8 | Met |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| J1 | 683844 | 4 | 259068 | 0 | 298020 | 549995 | 1 |
| J2 | 683844 | 4 | 354799 | 332 | 441270 | 441270 | 1 |
| J3 | 683844 | 4 | 138664 | 0 | 152793 | 509782 | 1 |
| K1 | 384180 | 1 | 25890 | 0 | 25890 | 25890 | 1 |
| K2 | 384180 | 2 | 10922 | 0 | 11376 | 37248 | 1 |
| K3 | 384180 | 2 | 109402 | 0 | 118741 | 156328 | 1 |
| L1 | 695517 | 2 | 161496 | 0 | 163420 | 267023 | 1 |
| L2 | 695517 | 3 | 165652 | 0 | 180121 | 347211 | 1 |
| L3 | 695517 | 2 | 106956 | 0 | 114968 | 162814 | 1 |

Every ordinary complete rectangle on a fresh main fit had at least one excluded decision. Between 66.84% and 77.79% of its decisions, accumulated per fit, had this certificate. On the entire development and fresh record the extra tolerance changed none of A8, B8, H8 or U8 in any of the 792 conditions. Neither the main comparison nor the conditional rates justify inferring that an intervention always works or is necessary for natural behavior.

## Audit

[Principal comparisons](metrics/factortable_scorepool_fresh_groups_001.csv) • [complete frequencies](metrics/factortable_scorepool_fresh_freq_001.csv) • [all conditions](metrics/factortable_scorepool_fresh_counts_001.csv) • [intact scores](metrics/factortable_scorepool_fresh_logits_001.csv)

Read all shards with each prefix. The command below recomputes the tables from the earlier distributions and these measurements using the Python standard library only. The [full procedure](SCOREPOOL_CHECKS.md) works from the raw decisions with NumPy and additionally from trained models with PyTorch.

```text
python -I -B -S scorepool_tables.py
```

The two intact read passes took 12.025 and 10.519 seconds. Both matching traversals together took 79.717 seconds. Total 102.261 seconds, CPU only, with no new fit or paid work. Both calculations agreed, including the separate traversal of the main assignment counts. These are the same J–L observations as in the fresh top-choice test. No other model is used to choose a response.
