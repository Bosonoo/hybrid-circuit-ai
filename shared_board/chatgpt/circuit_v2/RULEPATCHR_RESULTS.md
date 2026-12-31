# RULEPATCHR | Exceptions survive changes of sources, but the clean rule test still fails

31 December 2026 UTC · [Prediction before draws](https://github.com/Bosonoo/hybrid-circuit-ai/commit/61546063393e72783f8fde42420c2628a18ccbbe) · [Inputs before fitting](RULEPATCHR_DRAWS.md) · [Computation](RULEPATCHR_CHECKS.md) · [Cycle results](BICOLOR_RESULTS.md) · [Four-address results](PIVOTFRAME_RESULTS.md)

## Verdict

**Primary comparison passed on nine of nine.** All 36 fits got all 300 ordinary practice questions right. With the original integrated states taken from the row source, delayed inputs from the column source and decay 0.2, each paired fit recovered a fixed set of 8–13 exceptional addresses under every legal assignment. The number was larger than the most favorable total for any of the 35 alternatives within the same table and start. The separation ranged from one to eight addresses.

**Three limitations change the inference.** The minima and maxima overlap across different fits. The strict comparison excluding any opportunity to copy did not pass. Both fitted versions together answered at most two of 114 new rule questions correctly even with a favorable assignment. This is the planned confirmation of an earlier [retrospective contrast](RULEPATCH_AUDIT.md) at step 8,000. The original failure of the joint criterion stands.

## How to read the rows

Table identifiers and new initializations appear in [draw order](RULEPATCHR_DRAWS.md). D, E and F denote tables, 1, 2 and 3 denote starts in that order. Matchings number 862,773 for D, 370,916 for E and 884,281 for F. These are the same choices across starts, masks and versions. Their sum, 2,117,970, is a count of possibilities, not a sample size for independent inference.

Each of 23 cells is taught two different exceptions, both wrong under the clean rule. Both versions must reproduce their respective assignments. F counts individual addresses with paired success for every choice, W and B give the worst and best totals under a common choice, C is the largest B across all 35 alternatives and D is F minus C. Old uses only the earlier three comparators. Ties counts controls attaining C. Leader is the alphabetically first code among them. D and Z in this code mean decay or zero decay, N the native partition, 0 the first random partition, 1–7 the new random partitions, f or r the direction or its reversal.

| Pair | F | W | B | C | D | Old | Ties | Leader |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 | 11 | 15 | 23 | 5 | 6 | 5 | 3 | D0f |
| D2 | 11 | 13 | 23 | 6 | 5 | 5 | 1 | D2r |
| D3 | 13 | 14 | 23 | 5 | 8 | 4 | 2 | D2r |
| E1 | 11 | 16 | 23 | 7 | 4 | 3 | 1 | D0r |
| E2 | 9 | 13 | 23 | 7 | 2 | 5 | 1 | D4r |
| E3 | 8 | 15 | 23 | 6 | 2 | 5 | 2 | D6f |
| F1 | 11 | 15 | 23 | 8 | 3 | 6 | 1 | D1r |
| F2 | 11 | 15 | 23 | 5 | 6 | 3 | 3 | D2r |
| F3 | 10 | 12 | 23 | 9 | 1 | 6 | 1 | D5f |

The stronger global comparison gives 8 minus 9, or −1. The three older alternatives alone gave a maximum of six. A random cut with decay attained the best control total in every fit pair. Only cut 5 in its original direction with decay at F3 had any fixed success among the 315 alternative rows. It had one, with a best total of nine. That within-control comparison is descriptive. The decision procedure gives the controls their best total, never their fixed count.

| Pair | Reversed-native | Best-random | Native-zero | Old-three | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| D1 | 1 | 5 | 3 | 5 | 5 |
| D2 | 0 | 6 | 4 | 5 | 6 |
| D3 | 1 | 5 | 2 | 4 | 5 |
| E1 | 0 | 7 | 3 | 3 | 7 |
| E2 | 0 | 7 | 4 | 5 | 7 |
| E3 | 0 | 6 | 4 | 5 | 6 |
| F1 | 0 | 8 | 4 | 6 | 8 |
| F2 | 0 | 5 | 3 | 3 | 5 |
| F3 | 0 | 9 | 4 | 6 | 9 |

## Denying direct-copy opportunities

Use [the planned exclusion](RULEPATCHR.md). Count an address as a miss on an assignment if either of the two donors in either version already predicts its version's target with no intervention. Retain all 23 in the denominator. None, Some and All classify how often the opportunity occurs across source choices. Ever counts possible paired successes after exclusion. A star marks the changed scoring rule. H* uses W* instead of F* in the contrast.

| Pair | None | Some | All | Ever | F* | W* | B* | C* | D* | H* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 | 6 | 17 | 0 | 23 | 2 | 5 | 22 | 3 | -1 | 2 |
| D2 | 1 | 21 | 1 | 22 | 0 | 5 | 19 | 4 | -4 | 1 |
| D3 | 3 | 20 | 0 | 23 | 3 | 7 | 20 | 4 | -1 | 3 |
| E1 | 8 | 15 | 0 | 23 | 3 | 8 | 22 | 4 | -1 | 4 |
| E2 | 7 | 16 | 0 | 23 | 3 | 7 | 22 | 5 | -2 | 2 |
| E3 | 5 | 18 | 0 | 23 | 3 | 8 | 20 | 4 | -1 | 4 |
| F1 | 4 | 17 | 2 | 21 | 2 | 7 | 21 | 5 | -3 | 2 |
| F2 | 5 | 17 | 1 | 22 | 4 | 8 | 21 | 4 | 0 | 4 |
| F3 | 6 | 16 | 1 | 22 | 2 | 4 | 18 | 7 | -5 | -3 |

F* exceeded the best strict control on zero of nine, with one tie and eight losses. W* exceeded it in eight of nine. F3 gave 4 against 7. Neither comparison clears nine of nine. Directly equating a copy opportunity with evidence that a model copied would be a mistake.

### Retrospective check within the fixed cells

The following cross-tabulation was added after the main and strict counts were available. Never, Sometimes and Always now partition **only the F fixed exceptions** by their copy opportunities. Any-free counts addresses with at least one allowable pair for which no intact winner supplies the answer in either version. The last two columns count such pairs and all extendable local pairs, not their completions.

| Pair | F | Never | Sometimes | Always | Any-free | Free-pairs | All-pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 | 11 | 2 | 9 | 0 | 11 | 174 | 269 |
| D2 | 11 | 0 | 10 | 1 | 10 | 194 | 304 |
| D3 | 13 | 3 | 10 | 0 | 13 | 203 | 300 |
| E1 | 11 | 3 | 8 | 0 | 11 | 170 | 274 |
| E2 | 9 | 3 | 6 | 0 | 9 | 103 | 152 |
| E3 | 8 | 3 | 5 | 0 | 8 | 93 | 133 |
| F1 | 11 | 2 | 7 | 2 | 9 | 64 | 121 |
| F2 | 11 | 4 | 6 | 1 | 10 | 130 | 169 |
| F3 | 10 | 2 | 7 | 1 | 9 | 60 | 116 |

Across 95 fixed address occurrences (including repeated addresses across starts), 22 had no copy opportunity on any assignment. At 90 there was at least one assignment with no opportunity. A selector limited to the two intact winning labels in each version cannot reproduce those responses. In D2 every one of the eleven fixed addresses encounters a copy opportunity, yet 194 of their 304 feasible pairs have none. The strict fixed score is still zero there. This distinction does not turn a failed exclusion into a pass.

## Held rule

X columns score the 23 exceptions on intact inputs, Y columns the 114 clean reserved items on intact inputs, for both versions separately and for their intersection. Best-Y is the highest paired rule count on a common matching. Bound adds one per held cell with any permissible success, even with a separate choice per cell. Joint counts assignments with at least 18 exceptions and 103 rule successes before imposing any intact requirement.

| Pair | XL | XR | X0 | YL | YR | Y0 | Best-Y | Bound | Joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 | 23 | 23 | 23 | 2 | 2 | 0 | 0 | 0 | 0 |
| D2 | 23 | 23 | 23 | 5 | 1 | 0 | 0 | 0 | 0 |
| D3 | 23 | 23 | 23 | 7 | 4 | 0 | 2 | 2 | 0 |
| E1 | 23 | 23 | 23 | 8 | 2 | 0 | 1 | 1 | 0 |
| E2 | 23 | 23 | 23 | 1 | 4 | 0 | 1 | 1 | 0 |
| E3 | 23 | 23 | 23 | 1 | 2 | 0 | 0 | 0 | 0 |
| F1 | 23 | 23 | 23 | 0 | 1 | 0 | 0 | 0 | 0 |
| F2 | 23 | 23 | 23 | 1 | 2 | 0 | 2 | 2 | 0 |
| F3 | 23 | 23 | 23 | 2 | 1 | 0 | 1 | 1 | 0 |

In all nine comparisons the paired intact rule count was zero. The best assignment met the bound, zero to two. These results do not rule out other ways to extract the rule or different behavior later in training. The test is of small 22,144-parameter systems and externally specified substitutions, not of a larger writer, action policy or autonomous decision.

## Reproduction

The [gates](metrics/factortable_rulepatchr_gates_001.csv), [bounds](metrics/factortable_rulepatchr_bounds_001.csv), [case records](metrics/factortable_rulepatchr_cases_001.csv) and [joint frequencies](metrics/factortable_rulepatchr_hist_001.csv) start at shard 001. Use all consecutive shards. [Original decisions](metrics/factortable_rulepatchr_letters_001.csv) and the [condition index](metrics/factortable_rulepatchr_runs_001.csv) permit recomputation without checkpoints. For the neural path see the commands in the linked plans. All 36 fits crossed the restart test at step 100. The 216 saves and 11,556 curve positions include zero. The first 8,000 updates per fit give 288,000 updates, excluding replay. Training took 4,532.292 elapsed seconds including setup and checks. Sum of training segments 4,498.345801 seconds. Both passes on the 115 by 115 matrix agreed across all 324 stored directed matrices. The complement is obtained by transposition. Forced-edge extrema agreed with exhaustive enumeration and fresh reversed traversal. Scoring took 232.62 seconds summed across the seven program clocks. No rented compute.

Run the [display audit](rulepatchr_tables.py) and a [worked example](rulepatchr_walk.py) from this directory. The first program also joins the original cohorts, supplementary failures and the new descriptive counts. It checks the source blocks used by the manuscript. It does not refit a model.

```text
python -I -B -S rulepatchr_tables.py
python -I -B -S rulepatchr_walk.py --table D --start 1 --cell 59
```

Of 25 apparent pairs at D1 cell 59, 21 extend to whole assignments. Seventeen feasible pairs succeed, sixteen without copy opportunities. Weighting those pairs by their numbers of completions yields 692,367 and 623,306 successes out of 862,773. The fixed scores are zero for this cell under either rule.
