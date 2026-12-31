# FOURCORNERSR | A new test of recovery when intact answers cannot supply either symbol

31 December 2026 UTC. [Prediction](FOURCORNERSR.md) • [frozen draws and execution](FOURCORNERSR_DRAWS.md) • [separate eligibility check](fourcornersr_compare.py) • [earlier failed gate](FOURCORNERS_RESULTS.md)

**Primary finding.** All nine new fit pairs satisfied the conjunction. The recorded all-nine prediction passed. 36/36 fits mastered all 300 practice items. There were 0 ambiguous intact decisions among the source checks.

## Best assignment and prevalence

| Fit | N | B | OtherB | A | OtherA | H | U | Rate | EligibleRate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| J1 | 683844 | 5 | 0 | 450917 | 0 | 590619 | 1262143 | 65.94 | 46.79 |
| J2 | 683844 | 4 | 1 | 455512 | 332 | 597310 | 609448 | 66.61 | 98.01 |
| J3 | 683844 | 5 | 0 | 386879 | 0 | 517910 | 1108030 | 56.57 | 46.74 |
| K1 | 384180 | 1 | 0 | 235377 | 0 | 235377 | 284980 | 61.27 | 82.59 |
| K2 | 384180 | 3 | 0 | 121085 | 0 | 149551 | 343274 | 31.52 | 43.57 |
| K3 | 384180 | 3 | 0 | 296635 | 0 | 420174 | 464154 | 77.21 | 90.52 |
| L1 | 695517 | 4 | 0 | 338875 | 0 | 404751 | 623419 | 48.72 | 64.92 |
| L2 | 695517 | 4 | 0 | 380582 | 0 | 483863 | 868850 | 54.72 | 55.69 |
| L3 | 695517 | 2 | 0 | 191943 | 0 | 209463 | 325571 | 27.60 | 64.34 |

One comparison fixes the table and start. For each of N legal assignments, the same 23 sources are used across the entire panel and the same positions are used in both networks. A success on one rectangle requires all eight correct exchanged answers with neither required symbol the winner on any of its eight intact source predictions. B gives the most successes on a single assignment (0–6). A counts assignments with any success. Both must exceed their respective maxima OtherB and OtherA among 43 other choices of partition, orientation and decay. Each maximum can use a different alternative. H counts successes among all 6N opportunities and U counts opportunities satisfying the intact exclusion before scoring. Rates are 100 A/N and 100 H/U.

With equal weight on the legal assignments within a table, the chance of at least one such rectangle ranged from 27.60% to 77.21% across these fits. Results include unsuccessful assignments. All nine retained a strict advantage on both criteria. Under a stronger comparison H exceeded six times OtherA for every fit. The further predictions of a majority of assignments in each case and no positive control anywhere both **failed**.

The nonzero comparison is J2, split `cut1`, the same decay, on the fifth rectangle. It achieved one complete recovery in 332 of 683,844 assignments. The main split achieved at least one in 455,512 and up to four on the same fit. The eligible denominator for both is 609,448 rectangle occurrences. See the [per-condition counts](metrics/factortable_fourcornersr_away_counts_001.csv), [availability](metrics/factortable_fourcornersr_away_availability_001.csv) and [joint decisions](metrics/factortable_fourcornersr_away_summary_001.csv).

## Other registered checks

| Fit | Perfect | Ties | Primary | Majority | Strong | Zero | U | U0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| J1 | 4 | 0 | 1 | 1 | 1 | 1 | 1262143 | 1644813 |
| J2 | 4 | 0 | 1 | 1 | 1 | 0 | 609448 | 1386978 |
| J3 | 4 | 0 | 1 | 1 | 1 | 1 | 1108030 | 1112350 |
| K1 | 4 | 0 | 1 | 1 | 1 | 1 | 284980 | 972052 |
| K2 | 4 | 0 | 1 | 0 | 1 | 1 | 343274 | 895921 |
| K3 | 4 | 0 | 1 | 1 | 1 | 1 | 464154 | 1103583 |
| L1 | 4 | 0 | 1 | 0 | 1 | 1 | 623419 | 2123806 |
| L2 | 4 | 0 | 1 | 1 | 1 | 1 | 868850 | 746474 |
| L3 | 4 | 0 | 1 | 0 | 1 | 1 | 325571 | 1326367 |

Perfect counts fits, Ties counts ambiguous source winners. The last two columns count eligible opportunities with and without decay. The remaining columns are indicators. Majority means 2A > N (6/9). Strong means H > 6 OtherA (9/9). Zero means the best alternative B was zero (8/9). All-panel tests require nine. U does not depend on the partition. Counts with a given decay were compared against the numbers of perfect matchings after deleting disallowed source edges independently for each rectangle.

## Applying the original rule to the fresh results

| Fit | F1 | W1 | B1 | C1 | F4 | W4 | B4 | C4 | Met | Y0 | Ybest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| J1 | 12 | 16 | 24 | 7 | 1 | 1 | 6 | 0 | 1 | 0 | 0 |
| J2 | 14 | 17 | 24 | 7 | 1 | 1 | 6 | 1 | 1 | 0 | 1 |
| J3 | 12 | 16 | 24 | 6 | 1 | 1 | 6 | 0 | 1 | 0 | 0 |
| K1 | 21 | 21 | 23 | 6 | 4 | 4 | 5 | 0 | 1 | 0 | 0 |
| K2 | 16 | 19 | 23 | 7 | 2 | 2 | 5 | 0 | 1 | 0 | 1 |
| K3 | 17 | 19 | 24 | 5 | 1 | 2 | 6 | 0 | 1 | 0 | 0 |
| L1 | 10 | 14 | 24 | 6 | 0 | 0 | 6 | 0 | 0 | 0 | 0 |
| L2 | 14 | 15 | 24 | 7 | 0 | 1 | 6 | 0 | 1 | 0 | 1 |
| L3 | 17 | 18 | 24 | 5 | 2 | 2 | 6 | 0 | 1 | 0 | 0 |

F counts members successful for every assignment, W the worst total, B the best total and C the maximum B among the original 35 controls. The suffix 1 counts individual paired hits out of 24. The suffix 4 counts complete rectangles out of six. Met requires all practice fits, F1 > C1 and W4 ≥ 1. The previous prediction held on eight of nine here, compared with six of nine on the original tables. The earlier failure stands. Y0 is the intact paired count on 114 reserved rule questions. Ybest is the highest simultaneous paired count there under any main assignment.

| Fit | F1 | W1 | B1 | C1 | F4 | W4 | B4 | C4 | OrdinaryC1 | OrdinaryC4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| J1 | 2 | 9 | 22 | 7 | 0 | 0 | 5 | 0 | 8 | 1 |
| J2 | 2 | 4 | 22 | 5 | 0 | 0 | 4 | 1 | 7 | 1 |
| J3 | 5 | 8 | 22 | 9 | 0 | 0 | 5 | 0 | 10 | 1 |
| K1 | 5 | 9 | 18 | 5 | 0 | 0 | 1 | 0 | 9 | 0 |
| K2 | 6 | 11 | 20 | 9 | 0 | 0 | 3 | 0 | 10 | 1 |
| K3 | 5 | 9 | 20 | 6 | 0 | 0 | 3 | 0 | 7 | 0 |
| L1 | 2 | 4 | 22 | 8 | 0 | 0 | 4 | 0 | 9 | 0 |
| L2 | 2 | 6 | 22 | 7 | 0 | 0 | 4 | 0 | 8 | 0 |
| L3 | 2 | 8 | 18 | 7 | 0 | 0 | 2 | 0 | 10 | 0 |

This second table applies the intact exclusion and all 43 controls. The final columns give the corresponding unrestricted control ceilings.

On L1 the earlier claim fails because 9,930 of the 695,517 assignments give zero ordinary complete rectangles. A uniform draw of 100 assignments with replacement misses this failure with probability about 0.2374. This is a calculation on the known finite population. Reproduce by summing matches in the patterns files with table 3777132592, seed 2374233278, decay 1, split physical, mode paired and complete zero. For the stricter copy-excluded definition every worst count of complete rectangles is zero. The best joint score after exchange on new rule questions never exceeds one of 114 here. All uses of the exception targets concern examples included in the 300 training items.

## Reproduction

[Run identities](metrics/factortable_fourcornersr_runs_001.csv) • [response matrix](metrics/factortable_fourcornersr_letters_001.csv) • [distributions](metrics/factortable_fourcornersr_hist_001.csv) • [whole-rectangle decisions](metrics/factortable_fourcornersr_patterns_001.csv) • [tables](fourcornersr_tables.py)

Use all numbered shards. To check these displays against the published metrics from this directory, use isolated Python with assertions and no third-party dependencies.

```text
python -I -B -S fourcornersr_tables.py
```

The 36 fits used 288,000 full-batch optimizer steps. Elapsed fitting time was 4503.51 seconds. Two exam traversals, export, constrained optimization and complete enumeration took 293.381 seconds together. The comparison and independent eligibility counts took 21.018 seconds. Both traversals agreed. All data are synthetic and all work local on CPU, with no paid resources. Each initialization recurs on each table. These are exact counts for finite sets of interventions. Questions about the edited answers were familiar and access was externally arranged. The results do not demonstrate recovery on demand in conversation.
