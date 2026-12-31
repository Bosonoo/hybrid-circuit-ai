# TWOMATCH | A fresh test of conflicts involving just two assignments

31 December 2026 UTC. [Prediction](TWOMATCH.md) • [earlier results](TWOMATCH_DEVELOPMENT.md) • [proof and commands](TWOMATCH_PROOF.md) • [fresh paired fits](FOURCORNERSR_RESULTS.md)

**Both registered conjunctions failed.** Eight of the nine J–L fit pairs had positive counts under both rules and exceeded the best of 43 alternatives under both rules. On K1 the ordinary main condition had zero conflicts, tied with all 43 alternatives. The copy-excluded main condition on that fit had 3,451,550,827 conflicting pairs including repeated configurations. Every competing condition on K1 had zero under that rule as well. All required practice and source-winner checks passed. Do not interpret two positive totals as the same witness under both definitions.

## Counts using all ordinary hits

| Pair | N | C | Best | Direct | Rows | Columns | Lower | Blocks | Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| J1 | 683844 | 6513844401 | 97727580 | 1349865068 | 1939983843 | 4573860558 | 126504 | 3 | 0.464304 |
| J2 | 683844 | 11964976404 | 12343984 | 0 | 11964976404 | 0 | 206964 | 3 | 0.852859 |
| J3 | 683844 | 6079710682 | 114112525 | 283620124 | 2609517372 | 3470193310 | 138620 | 4 | 0.433359 |
| K1 | 384180 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.000000 |
| K2 | 384180 | 210516392 | 32951783 | 871341 | 210516392 | 0 | 10540 | 2 | 0.047544 |
| K3 | 384180 | 46860042 | 0 | 645446 | 45931348 | 928694 | 4772 | 1 | 0.010583 |
| L1 | 695517 | 4264685678 | 0 | 13897408 | 2502125989 | 1762559689 | 109370 | 4 | 0.293867 |
| L2 | 695517 | 2405501124 | 0 | 356228393 | 1478029295 | 927471829 | 101866 | 2 | 0.165756 |
| L3 | 695517 | 1591811876 | 0 | 42405590 | 1519773594 | 72038282 | 94940 | 3 | 0.109687 |

## Counts after intact-answer exclusion

| Pair | N | C | Best | Direct | Rows | Columns | Lower | Blocks | Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| J1 | 683844 | 8112516917 | 0 | 279569130 | 5800281480 | 2312235437 | 231372 | 5 | 0.578257 |
| J2 | 683844 | 3141789288 | 12343984 | 228254330 | 492915488 | 2648873800 | 161377 | 3 | 0.223946 |
| J3 | 683844 | 4484371215 | 0 | 458004718 | 3093497162 | 1390874053 | 120258 | 5 | 0.319644 |
| K1 | 384180 | 3451550827 | 0 | 364583415 | 0 | 3451550827 | 97320 | 2 | 0.779515 |
| K2 | 384180 | 1581506242 | 0 | 0 | 125590673 | 1455915569 | 22373 | 3 | 0.357175 |
| K3 | 384180 | 106670880 | 0 | 12531337 | 39596068 | 67074812 | 6026 | 2 | 0.024091 |
| L1 | 695517 | 12603939499 | 0 | 444804869 | 1111725298 | 11492214201 | 205718 | 6 | 0.868501 |
| L2 | 695517 | 10233047310 | 0 | 1269122398 | 1610396388 | 8622650922 | 249533 | 6 | 0.705129 |
| L3 | 695517 | 2558494763 | 0 | 156567338 | 639668727 | 1918826036 | 93776 | 3 | 0.176298 |

Each row combines six rectangles in one fit pair, one observation per rectangle and unordered pair of distinct assignments. N counts assignments. C counts conflicts after dropping every complete occurrence locally. Best is the maximum C among the 43 alternative conditions. Direct counts those conflicts whose relevant two path donors share a source row or column that prevents their joint use. Rows and Columns partition C by the roles of the path donors. Lower adds the six lower bounds on lost paired answers, keeping the largest of three bounds on each rectangle. Blocks counts the rectangles with a positive C. Rate is 100 C divided by 3 N (N−1). Assignment and pair counts share the same observations many times over. They have no independent-sample interpretation.

## Why dropping hits can introduce conflicts

Consider K1, rectangle 4 (zero-based block index 3), with assignment ranks 188,106 and 97,744 (one-based). The rows are 0 and 12 and the columns are 14 and 17. The two shared sources are (0,22) and (12,2). Both ordinary patterns are 1111, so both drop out. After copy exclusion their success strings in row order are 1011 and 1101. The first succeeds on both cells of the first column. The second succeeds on both cells of the second column. They share the two row donors, requiring opposite orders of the same two contributions. Each individual pattern admits an additive explanation.

Exclusion acts **before** discarding complete patterns. A previously complete pattern can lose a cell and thus contribute its remaining comparisons. The ordinary zero does not rule out longer cycles involving more assignments. In particular one should not use these counts to infer a value of the earlier shared-order cost.

Across the 54 rectangle positions from nine fit pairs, 22 gave an ordinary conflict and 35 gave a conflict after copy exclusion. The overlap is intentional. In J2 ordinary and K2 copy-excluded all conflicts would be missed by checking only direct donor collisions. Each of the 57 positive fit, rule and rectangle combinations has an independently verified example. Of those examples 44 use paths along rows and 13 use paths along columns. The examples were selected deterministically.

## Audit

[Main totals](metrics/factortable_twomatch_fresh_groups_001.csv) • [per-rectangle and control counts](metrics/factortable_twomatch_fresh_counts_001.csv) • [projection multiplicities](metrics/factortable_twomatch_fresh_local_001.csv) • [individual short proofs](metrics/factortable_twomatch_fresh_witness_001.csv)

Include all consecutive numbered shards. For the development and fresh results together run the following from the project directory with ordinary isolated Python and assertions. It reconstructs each ranked assignment and checks both hit patterns and the conflict directly from the saved response letters. The full calculation uses NumPy as described in [the verification record](TWOMATCH_PROOF.md).

```text
python -I -B -S twomatch_tables.py
```

The first calculation took 31.711 seconds and the second 22.254 seconds. They agreed on all 4,153 weighted local configurations, 4,752 per-rectangle rows, 57 short witnesses and 18 main totals. No new fits, paid compute, human subjects or live devices. Repeated assignments do not supply independent statistical replications.
