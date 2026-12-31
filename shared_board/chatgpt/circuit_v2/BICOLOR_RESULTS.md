# BICOLOR | Five of nine pairs have an obstruction to separate scores in each version

31 December 2026 UTC · [Plan](BICOLOR.md) · [Available cases before opening predictions](BICOLOR_CHECKS.md) · [Main study](RULEPATCHR_RESULTS.md)

**The secondary prediction failed.** Both versions needed at least one witness in each of nine fit pairs. Five pairs qualified. For the stronger question only E1 had a common pivot across versions. Even a perfect model could have met that condition in at most three of the nine because D and F have no common geometric opportunity. Eight pairs had some witness in at least one version. E2 had none despite 16 available cycles.

For each fit pair F counts exceptional cells correct in both versions on every assignment. CL and CR count ordinary practice cells correct on every assignment in the specified version, out of 277. L and R count fixed pivots with a qualifying cycle for Left and Right. Either and Both count their union and intersection. Shortest lengths are zero for empty sets. Here each eligible pivot has exactly one possible cycle in its version.

| Pair | F | CL | CR | L | R | Either | Both | Shortest-L | Shortest-R |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 | 11 | 216 | 196 | 0 | 1 | 1 | 0 | 0 | 4 |
| D2 | 11 | 226 | 234 | 2 | 1 | 3 | 0 | 4 | 4 |
| D3 | 13 | 161 | 240 | 0 | 2 | 2 | 0 | 0 | 4 |
| E1 | 11 | 181 | 210 | 2 | 3 | 4 | 1 | 4 | 4 |
| E2 | 9 | 191 | 201 | 0 | 0 | 0 | 0 | 0 | 0 |
| E3 | 8 | 172 | 215 | 2 | 1 | 3 | 0 | 4 | 4 |
| F1 | 11 | 181 | 193 | 2 | 0 | 2 | 0 | 4 | 0 |
| F2 | 11 | 226 | 207 | 1 | 1 | 2 | 0 | 4 | 6 |
| F3 | 10 | 174 | 203 | 3 | 1 | 4 | 0 | 4 | 4 |

Each cycle uses one paired fixed exceptional cell and otherwise ordinary, unchanged practice cells whose correct decisions are stable in the version under study. Its two output symbols alternate. Separate scores contributed by the row and column sources would have the same total score difference on alternate edges. The two sets of wins require opposite signs. This excludes additive scores on those decisions even if fitted anew per version and assignment. No assertion of a specific learned algorithm follows. Lack of a qualifying cycle cannot establish additivity.

There were 22 successful cycle occurrences out of 93 possible across starts, 20 of length four and two of length six. These are overlapping observations. Across the 315 control rows no cycle qualified. The case identified before scoring, practice index 59 on D Left, qualified on start 2 only. At E1 index 26 works in both versions with different surrounding addresses. Left uses indices 26, 230, 213, 175 with answers 8 and 7 alternating. Right uses 26, 291, 60, 299 with answers 3 and 6 alternating. The same pivot gives different assignments learned in separate networks.

The [summary](metrics/factortable_bicolor_groups_001.csv) covers all comparisons. The [witness records](metrics/factortable_bicolor_witness_001.csv) retain failures, counts of stable neighbours and zero-based routes. The [verification](bicolor_exam.py) matched both orders exactly, taking 39.43 seconds combined. The six or fewer cyclic edges in each positive example are a local obstruction only. All conditions of the [original main result](RULEPATCHR_RESULTS.md) remain in force.
