# TWOMATCH | Two incomplete assignments on each development fit

31 December 2026 UTC. [Question and exploratory history](TWOMATCH.md) • [two-path proof and commands](TWOMATCH_PROOF.md) • [earlier order costs](SAMEORDER_RESULTS.md)

These are **development** results on the same G–I data used to formulate this question. The fresh test on J–L is separate. Both ordinary and copy-excluded responses give a contradictory pair in each of nine settings. The direct collision subset is empty in H2 ordinary despite 118,815,825 contradictory pairs. Requiring immediate source collisions would have missed a case.

## Counts using all ordinary hits

| Pair | N | C | Best | Direct | Rows | Columns | Lower | Blocks | Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 5356252 | 78776175179 | 0 | 25352224 | 78043143943 | 733031236 | 747266 | 3 | 0.091528 |
| G2 | 5356252 | 113313142942 | 0 | 15345099628 | 92226493712 | 21086649230 | 787341 | 2 | 0.131655 |
| G3 | 5356252 | 125730277698 | 0 | 1178730710 | 78816883290 | 46913394408 | 946753 | 3 | 0.146082 |
| H1 | 561695 | 214536116 | 0 | 47580 | 213403960 | 1132156 | 11375 | 2 | 0.022666 |
| H2 | 561695 | 118815825 | 2647306 | 0 | 116745390 | 2070435 | 5790 | 1 | 0.012553 |
| H3 | 561695 | 271662723 | 0 | 24394700 | 237258675 | 34404048 | 49613 | 2 | 0.028702 |
| I1 | 767352 | 207837081 | 0 | 71723022 | 204903089 | 2933992 | 44598 | 1 | 0.011766 |
| I2 | 767352 | 1818045258 | 0 | 829602933 | 1705033052 | 113012206 | 68907 | 3 | 0.102919 |
| I3 | 767352 | 565868613 | 24237336 | 40987605 | 300036257 | 265832356 | 45992 | 2 | 0.032034 |

## Counts after intact-answer exclusion

| Pair | N | C | Best | Direct | Rows | Columns | Lower | Blocks | Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 5356252 | 205338909886 | 0 | 7157730231 | 104355999252 | 100982910634 | 1364844 | 5 | 0.238577 |
| G2 | 5356252 | 299940310055 | 0 | 15086900061 | 140826565957 | 159113744098 | 1724465 | 6 | 0.348491 |
| G3 | 5356252 | 201408910870 | 0 | 14717580013 | 92277498954 | 109131411916 | 1229668 | 5 | 0.234011 |
| H1 | 561695 | 931028465 | 0 | 262474528 | 636604896 | 294423569 | 58050 | 4 | 0.098365 |
| H2 | 561695 | 3849083449 | 0 | 46309256 | 980244460 | 2868838989 | 204597 | 5 | 0.406664 |
| H3 | 561695 | 644959055 | 0 | 10858566 | 50281612 | 594677443 | 81086 | 4 | 0.068141 |
| I1 | 767352 | 8270610199 | 0 | 748917015 | 2340028180 | 5930582019 | 158663 | 5 | 0.468196 |
| I2 | 767352 | 7425993272 | 0 | 1701112362 | 1761002921 | 5664990351 | 144924 | 3 | 0.420382 |
| I3 | 767352 | 13418316391 | 0 | 8503829488 | 10521648163 | 2896668228 | 363147 | 4 | 0.759605 |

Each row combines six rectangles in one fit pair, one observation per rectangle and unordered pair of distinct assignments. N counts assignments. C counts conflicts after dropping every complete occurrence locally. Best is the maximum C among the 43 alternative conditions. Direct counts those conflicts whose relevant two path donors share a source row or column that prevents their joint use. Rows and Columns partition C by the roles of the path donors. Lower adds the six lower bounds on lost paired answers, keeping the largest of three bounds on each rectangle. Blocks counts the rectangles with a positive C. Rate is 100 C divided by 3 N (N−1). Assignment and pair counts share the same observations many times over. They have no independent-sample interpretation.

## A small witness checked against the response matrix

Take G1. Its second rectangle has rows 10 and 18, columns 2 and 6. In the Left fit the symbols are 4 and 20 across row 10, 20 and 4 across row 18. Right reverses these assignments. An ordinary hit requires both taught answers at that address. The ranks are one-based in increasing degree order as in the [rank verifier](twomatch_rank.py). Coordinates and stored donor IDs are zero-based.

| Assignment | Row 10 donor | Row 18 donor | Column 2 donor | Column 6 donor | Ordinary | Exclusion |
| ---: | --- | --- | --- | --- | --- | --- |
| 2,260,832 | (10, 7) | (18, 19) | (19, 2) | (7, 6) | 1101 | 1100 |
| 4,607,278 | (10, 0) | (18, 1) | (19, 2) | (7, 6) | 0111 | 0111 |

Read hits in row-major order. No line gives all four successes. In an additive score of 4 minus 20, row 10 on the first line requires that column 2 has a larger contribution than column 6. Row 18 on the second line requires the reverse. The two column inputs are unchanged. Each example by itself allows an additive account. Together they do not, even if the scores can be chosen after seeing the answers. The same pair works under both definitions of a hit.

On G–I there are 19 ordinary rectangle positions with positive shared-order loss R on the incomplete occurrences, out of 54. After copy exclusion there are 41 of 54. Matching the [decomposition](metrics/factortable_orderprofile_partial_orders_001.csv) by table, seed, rule and block to the [verified witnesses](metrics/factortable_twomatch_first_witness_001.csv) shows that every positive R here has a two-assignment witness and every zero R lacks one. This is an observation on these cases. Longer cycles remain possible in general. The counts across the rules overlap.

## Audit

[Main totals](metrics/factortable_twomatch_first_groups_001.csv) • [per-rectangle and control counts](metrics/factortable_twomatch_first_counts_001.csv) • [projection multiplicities](metrics/factortable_twomatch_first_local_001.csv) • [individual short proofs](metrics/factortable_twomatch_first_witness_001.csv)

Include all consecutive numbered shards. For the development results alone run the following from the project directory with ordinary isolated Python and assertions. It reconstructs each ranked assignment and checks both hit patterns and the conflict directly from the saved response letters. The full calculation uses NumPy as described in [the verification record](TWOMATCH_PROOF.md).

```text
python -I -B -S twomatch_tables.py --original-only
```

The first calculation took 102.785 seconds and the second 44.791 seconds. They agreed on all 7,430 weighted local configurations, 4,752 per-rectangle rows, 60 short witnesses and 18 main totals. CPU only, with no new fit or paid resources. Each of the three tables reuses the same three starting seeds. The two scoring rules apply to the same predictions.
