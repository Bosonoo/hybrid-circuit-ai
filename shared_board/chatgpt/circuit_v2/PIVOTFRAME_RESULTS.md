# PIVOTFRAME | Stable four-address decisions recur across starts, with three missed pivots

31 December 2026 UTC · [Plan](PIVOTFRAME.md) · [Checks](PIVOTFRAME_CHECKS.md) · [Main study](RULEPATCHR_RESULTS.md) · [Additive scores](BICOLOR_RESULTS.md)

**The first prediction failed.** Six of nine fit pairs gave J = F > 0. There were qualifying frames at 92 of the 95 fixed occurrences across the nine rows. A single failure would have sufficed to reject the prediction.

**The distinct cross-start prediction passed.** On every table at least one identical pivot and its identical three neighbouring addresses succeeded on all three starts. D had four such pivots, E one and F two. These are addresses shared by the different networks. The state vectors themselves are not required to be equal.

The first column after the fit counts opportunities under the geometry alone, out of 23. C is the number of ordinary practice cells stable across both versions on every assignment, out of 277. F counts paired fixed exceptions. H and J count pivots with suitable adjacent answers and with an additional qualifying opposite answer. Frames counts distinct four-address configurations. In an all row the cells themselves must be common to all three starts.

| Pair | Possible | C | F | H | J | Frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 | 23 | 155 | 11 | 11 | 11 | 113 |
| D2 | 23 | 192 | 11 | 10 | 10 | 240 |
| D3 | 23 | 139 | 13 | 13 | 13 | 111 |
| D all | 23 | 63 | 5 | 5 | 4 | 16 |
| E1 | 23 | 137 | 11 | 11 | 11 | 95 |
| E2 | 23 | 148 | 9 | 8 | 8 | 118 |
| E3 | 23 | 130 | 8 | 8 | 8 | 73 |
| E all | 23 | 43 | 1 | 1 | 1 | 2 |
| F1 | 23 | 133 | 11 | 11 | 10 | 88 |
| F2 | 23 | 173 | 11 | 11 | 11 | 168 |
| F3 | 23 | 128 | 10 | 10 | 10 | 90 |
| F all | 23 | 41 | 4 | 2 | 2 | 5 |

D2 index 42 and E2 index 40 had no qualifying pair of adjacent addresses. F1 index 28 had eleven possible pairs of adjacent cells, none with the required opposite corner. All 23 geometric opportunities existed on each table. No pivot was removed from the denominator. The only control with a nonzero F, cut 5 with decay at F3, had no paired stable ordinary addresses. No control produced a frame.

## Exact examples across starts

Practice indices count from zero. Each row gives the pivot, the neighbour on the same row, the neighbour on the same column, and the opposite corner. One working example is shown for each surviving pivot. There are 23 common frames in total.

| Table | Pivot | Same row | Same column | Opposite |
| --- | ---: | ---: | ---: | ---: |
| D | 37 | 132 | 74 | 169 |
| D | 56 | 5 | 15 | 257 |
| D | 78 | 87 | 296 | 65 |
| D | 166 | 0 | 5 | 74 |
| E | 27 | 12 | 153 | 169 |
| F | 49 | 133 | 151 | 292 |
| F | 101 | 22 | 276 | 33 |

For any single assignment the row source is identical at the pivot and the same-row neighbour, yet the outputs differ. The corresponding column comparison also gives different outputs. Ignoring either source cannot explain all four decisions. Additive scores, however, can reproduce four distinct class winners on a rectangle. Use [the alternating test](BICOLOR_RESULTS.md) for the different question about additivity.

The [group table](metrics/factortable_pivotframe_groups_001.csv) includes all 36 conditions at each fit pair, intersections and geometric controls. Each [position record](metrics/factortable_pivotframe_positions_001.csv) gives a witness or a missing marker, with all subsequent shards required. The two implementations agreed exactly, including intersections formed in either order. Fresh reverse and forward runs of [the scorer](pivotframe.py) took 43.11 seconds combined. No new training or evaluation data.
