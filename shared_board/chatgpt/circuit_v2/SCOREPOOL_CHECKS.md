# SCOREPOOL | Measurement and checks

[Prediction](SCOREPOOL.md) • [measurement](scorepool.py) • [independent calculation](scorepool_check.py) • [fixtures](test_scorepool.py)

31 December 2026 UTC, before measuring intact-score dominance on trained models. No additional training is required. Both designs use 115 potential donors, two opposing labelings per decay and the same set of eleven masks in either orientation. Run from this directory with ordinary Python assertions, one CPU numerical thread, CPython 3.13.14, NumPy 2.5.5 and, for the read command, CPU PyTorch 2.14.1. Original denotes G, H, I. Omit --original on every line to reproduce J, K, L using their own saved fits.

```text
python -I -B test_scorepool.py
python -I -B -u scorepool.py read WORK --original
python -I -B -u scorepool.py read WORK --original --reverse --elapsed S1
python -I -B -u scorepool.py measure --original --elapsed S2
python -I -B -u scorepool.py measure --original --reverse --elapsed S3
```

WORK is the external trusted private directory for the corresponding fit. Replace S1, S2, S3 by cumulative elapsed seconds for the previous measurements in the same cohort, rounded up. When only the published synthetic logit tables are available, omit both read invocations and start elapsed time from zero. Use --write only on the first forward invocation for each new table during archive creation. An existing table must reproduce the same bytes. The reverse process reloads the model and reverses presentation within the batch. A separate enumeration reverses the graph orientation and uses the same original assignment and cutoff definitions.

## Record layout

The record prefixes are factortable_scorepool_first and factortable_scorepool_fresh. Every file has a consecutive three-digit shard suffix. Read in numeric order. Logits files store each 32-bit floating point number as the unsigned integer having the same bit pattern. Labels p0 to p22 are in the order used in the interventions. One exact comparison converts the values to integers in units of 2 to the power −149. The other reconstructs the single-precision numbers exactly in double precision and compares them directly. Every intact top prediction has to agree with its previously published value. An ambiguous top without a gap exceeding 0.000001 is a failed condition, even if its tie-breaking index would have been correct.

Frequency files give the number of rectangle occurrences in each of nine bins d0 through d8. Count a slot at most once even if several competitors dominate it. The bins refer to all occurrences, those eligible under the prior top-choice exclusion, complete occurrences, and the intersection of eligibility with completion. Check all four totals against the earlier matching distributions. For a complete occurrence, d0 means all eight decisions individually have a possible monotone explanation. Such a collection need not share one common rule.

Counts files give A8, B8, H8, U8 as defined in the protocol. U8 counts all opportunities with d = 8, ignoring success. An R prefix denotes the stricter two-lead comparison. The k0 through k6 columns count assignments with exactly that many d = 8 completions. The r columns repeat this for the stricter comparison. Complete counts all complete occurrences, some counts those with at least one decision ruled out and individuals sums d over complete occurrences. Groups files give the registered comparisons, including the largest alternative A8 at each setting and all failures.

## Independence

The first pass constructs bitmaps of assignment membership for individual edges. For each corner the disjoint intersections of its row and column donor bitmaps account for every assignment. A bitwise dynamic program sums dominated decisions and intersects success masks. The second calculation visits assignments by an independent depth-first walk from the opposite side of the graph, prunes infeasible branches by Boolean reachability, reconstructs the target pair from the two edited courses and evaluates the per-rival minimum on each candidate pair at the principal setting. It checks the entire seven-bin distribution of exact d = 8 completion counts. Both calculations use the same public model records and original graph. These are consistency checks on one measurement.

The first small brute-force test incorrectly treated a tied maximum as a winning intact donor. It failed on the implication from d = 8 to exclusion. The toy reference now requires a unique winning value, consistent with the discrete decision rule for its integer scores. No production calculation was changed. All six tests then passed. The toy tests include graph sizes four through seven, small exact comparisons, more than one simultaneous rectangle, second-place recoveries, equality at and above the cutoff, empty and saturated outcomes and checks on independent traversal.
