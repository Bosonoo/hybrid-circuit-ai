# SCOREPOOL | Intact score pooling on the development tables

31 December 2026 UTC. [Analysis plan](SCOREPOOL.md) • [records and commands](SCOREPOOL_CHECKS.md) • [initial results](FOURCORNERS_RESULTS.md)

We inspected the original top decisions and selected this test before inspecting the intact ranks for this analysis. The stronger exclusion occurred in all nine main comparisons. The fraction of assignments exhibiting it ranged from 3.65 to 58.26 percent. The maximum across all 43 alternatives was zero for every pair. G, H and I supplied the development data. The prediction on the other three tables is separate.

## When even a shared second choice is insufficient

| Fit | N | B8 | A8 | Best | H8 | U8 | Rate | Conditional |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 5356252 | 4 | 1647290 | 0 | 1894557 | 2253493 | 30.75 | 84.07 |
| G2 | 5356252 | 4 | 1165409 | 0 | 1245292 | 1964766 | 21.76 | 63.38 |
| G3 | 5356252 | 2 | 195690 | 0 | 197145 | 1701855 | 3.65 | 11.58 |
| H1 | 561695 | 2 | 67196 | 0 | 69567 | 81701 | 11.96 | 85.15 |
| H2 | 561695 | 3 | 129969 | 0 | 137903 | 219699 | 23.14 | 62.77 |
| H3 | 561695 | 4 | 327221 | 0 | 402833 | 615874 | 58.26 | 65.41 |
| I1 | 767352 | 4 | 185817 | 0 | 214580 | 272731 | 24.22 | 78.68 |
| I2 | 767352 | 2 | 261936 | 0 | 262402 | 379855 | 34.14 | 69.08 |
| I3 | 767352 | 3 | 65502 | 0 | 66879 | 180440 | 8.54 | 37.06 |

Each line is a paired fit. N is the number of common donor assignments. An opportunity is one rectangle in one assignment. U8 counts those where the required answer is weakly dominated by some other symbol on both intact sources at every one of the eight decisions. H8 counts the subset where all eight exchanged answers are nevertheless correct. B8 is the best simultaneous total. A8 counts assignments exhibiting at least one such complete rectangle. Best is the maximum A8 of the 43 alternatives. Rate is 100 A8/N and Conditional is 100 H8/U8.

These are exact assignment frequencies with shared sources and repeated local combinations. They do not estimate field performance or give independent neural sample sizes. The main condition supplies one network's own integrated variables from a source with the requested row and its delays from a source with the requested column. The two networks use identical source indices and the same split at decay 0.2. Each network has 22,144 trainable parameters.

## Which outputs does this exclude?

| Fit | Complete | Some | Individuals | Denominator | Percent |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1 | 21442877 | 21442877 | 130917840 | 171543016 | 76.32 |
| G2 | 21155535 | 21155535 | 115758575 | 169244280 | 68.40 |
| G3 | 13261546 | 13261546 | 74770871 | 106092368 | 70.48 |
| H1 | 3134702 | 3134702 | 17153427 | 25077616 | 68.40 |
| H2 | 2487127 | 2487127 | 14179041 | 19897016 | 71.26 |
| H3 | 2002929 | 2002929 | 11791845 | 16023432 | 73.59 |
| I1 | 3359635 | 3359635 | 20093344 | 26877080 | 74.76 |
| I2 | 2681717 | 2681717 | 16304076 | 21453736 | 76.00 |
| I3 | 3206361 | 3206361 | 17446975 | 25650888 | 68.02 |

Complete counts all complete rectangles before any score exclusion. Some counts the occurrences in which at least one of the eight decisions excludes the examiner. Individuals counts all such decisions, with eight times Complete as the denominator. The success criterion remains all eight correct exchanged decisions. Read the full histograms, including zero and low counts, alongside these summaries.

| Fit | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 0 | 0 | 71265 | 332027 | 1550953 | 3747936 | 7243692 | 6602447 | 1894557 |
| G2 | 0 | 0 | 176806 | 1177507 | 3284332 | 6369955 | 5388498 | 3513145 | 1245292 |
| G3 | 0 | 0 | 0 | 132563 | 1353939 | 4614613 | 4435801 | 2527485 | 197145 |
| H1 | 0 | 328 | 20278 | 183722 | 544374 | 803451 | 780784 | 732198 | 69567 |
| H2 | 0 | 518 | 5666 | 79963 | 247456 | 728531 | 818031 | 469059 | 137903 |
| H3 | 0 | 200 | 19797 | 99128 | 299020 | 430970 | 375794 | 375187 | 402833 |
| I1 | 0 | 0 | 1259 | 14986 | 347450 | 699461 | 1131170 | 950729 | 214580 |
| I2 | 0 | 0 | 8097 | 48313 | 230489 | 488927 | 827287 | 816202 | 262402 |
| I3 | 0 | 0 | 5004 | 163598 | 539991 | 872218 | 1020610 | 538061 | 66879 |

For each original intact decision a unique maximum requires the ordinary tolerance. To test impossibility at the target, compare the two intact score vectors with a common rival. Requiring both leads for that rival to exceed the tolerance makes a narrower certificate. The stricter counts follow. Met always gives the original prediction at the exact threshold.

| Fit | N | RB8 | RA8 | Alternative | RH8 | RU8 | Met |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 5356252 | 4 | 1647290 | 0 | 1894557 | 2253493 | 1 |
| G2 | 5356252 | 4 | 1165409 | 0 | 1245292 | 1964766 | 1 |
| G3 | 5356252 | 2 | 195690 | 0 | 197145 | 1701855 | 1 |
| H1 | 561695 | 2 | 67196 | 0 | 69567 | 81701 | 1 |
| H2 | 561695 | 3 | 129969 | 0 | 137903 | 219699 | 1 |
| H3 | 561695 | 4 | 327221 | 0 | 402833 | 615874 | 1 |
| I1 | 767352 | 4 | 185817 | 0 | 214580 | 272731 | 1 |
| I2 | 767352 | 2 | 261936 | 0 | 262402 | 379855 | 1 |
| I3 | 767352 | 3 | 65502 | 0 | 66879 | 180440 | 1 |

## Recheck

[Principal comparisons](metrics/factortable_scorepool_first_groups_001.csv) • [complete frequencies](metrics/factortable_scorepool_first_freq_001.csv) • [all conditions](metrics/factortable_scorepool_first_counts_001.csv) • [intact scores](metrics/factortable_scorepool_first_logits_001.csv)

Read all shards with each prefix. The command below recomputes the tables from the earlier distributions and these measurements using the Python standard library only. The [full procedure](SCOREPOOL_CHECKS.md) works from the raw decisions with NumPy and additionally from trained models with PyTorch.

```text
python -I -B -S scorepool_tables.py --original-only
```

Elapsed measurement time 251.309 seconds across two intact score passes and two full computations. The independent direct traversal of the main condition agreed with the bitmap calculation on every simultaneous-count bin. The narrower test yielded the same main A8, B8, H8 and U8 on these data. No rental, new fit or guard intervention. Neither a hidden-state lookup nor class-specific adjustments are excluded. A human-designed intervention supplied the row and column access.
