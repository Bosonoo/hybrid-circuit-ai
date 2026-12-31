# A second audit of opposite exceptions

Follow-up to [RULEPATCH](RULEPATCH.md). This is a retrospective analysis of the [released decisions](metrics/factortable_rulepatch_runs_001.csv). It introduces no new fit, partition, label or success criterion. The registered joint test failed.

## Different orders of quantification

Fix table, start, training treatment and endpoint. A source is an edge of the monitoring graph. A target is never an edge. A perfect matching supplies a single edge e incident on the target row and a different edge f incident on the target column. A hit requires both models to give the answer they personally learned for that exception. The answers have to differ. Both models use the same two source indices. Their numerical states stay separate.

* **Fixed successes** count targets correct for every matching. Sum the minimum bit at each target. The set can depend on the fit.
* **Worst score** minimizes the sum over matchings. It is at least the fixed count. Different matchings can be wrong on disjoint cells.
* **Best control** maximizes the sum, giving each comparator the benefit of choosing any matching after grading.

The state split with decay had 9–19 fixed successes at 8,000 and 9–19 at 32,000, out of 23. Across the same nine starts for each time the largest total in any of the three controls was 7 early and 8 late. The fixed successes suffice for a cross-configuration separation even before counting any of the remaining successes. There is no claim of one universal list of nine shared between fits. The three controls use one preset random split with decay, the original split without decay and that random split without decay. This is a finite comparison.

The stricter score gives zero for any target where either source already answered that version's question with the desired symbol in either model. The denominator stays 23. Comparing the minimum *total* with the maximum strict total among the controls for the same start and time gives 15 strict wins, one tie and two reversals among 18 contrasts. The 8,000-step reversal is C1 (4 versus 5). At 32,000 A1 reverses (3 versus 4) and C1 ties (3 versus 3). Dependency across endpoints is substantial.

## Why a second algorithm works

[The main reducer](rulepatch_grade.py) includes every matching. The [second implementation](exception_sources.py) neither calls that reducer nor generates the list. It decodes each saved decision directly, including the diagonal check against unmodified monitoring outputs. It uses the same cell definitions, predictions and tie convention. It is an independent computation of the stated statistics on shared evidence.

1. For each target build all incident row/column source pairs. Force the two edges. Match the remaining rows by searching for augmenting paths, excluding the locked columns. A full assignment is a witness. If insertion fails, a larger matching on the rows already considered would have to differ along an augmenting path from the unmatched row, contrary to the failed search. Each admitted pair is therefore realized by some matching and all realizable pairs are admitted.
2. Count cells won for all such pairs and cells won for at least one. These give lower and upper bounds for a single common matching. Allowing locally incident but nonextendable pairs gives a looser upper bound. Choosing source pairs separately in the two networks relaxes the problem still further.
3. For an exact maximum, consider the realizable winning pairs for each of the 23 targets. For a minimum use losing pairs and subtract their maximum from 23. Branch on enforcing one of the pairs for a target or skipping that target. Discard conflicting options, sets with no completion and branches whose current count plus remaining targets cannot beat the best witness. Skipping puts no constraints on eventual success and can undercount a particular witness. For every optimal matching a branch exists that enforces its successful targets and skips just its failures. The upper bound on the number of *enforced* successes suffices by that branch argument. At termination verify the optimum by regrading the completed witness directly.
4. Repeat with reversed edge, target and insertion order. Compare every reported extremum with the histogram. Run the same procedure with strict scoring. In this second run the additional cellwise checks keep the original unconditional definition. Tests include nonextendable pairs, conflicting edges, a necessary skip and brute force for graph orders 2 through 6.

The separate best possible number of reserved successes under the state split and decay was 74/114 with a common matching, 84 allowing a different realizable matching per target, 85 allowing a possibly nonextendable local pair per target, and 89 allowing different local choices for each network. These are maxima across fits at 32,000. The 103 target fails even under the last relaxation. The largest *individual network* local coverage was 108. Different address rules, representations, probes or more training lie outside the bounds.

## Repeat

From the V2 directory or the offline source subset use Python 3.13 in separate processes, with assertions enabled. Only the standard library is required here. For the primary counts, training, restart and grading instructions see [the original execution record](RULEPATCH_CHECKS.md).

```text
python -I -B test_exception_sources.py
python -I -B exception_sources.py
python -I -B exception_sources.py --reverse
python -I -B exception_tables.py
```

The two visit counts are 2,638 and 2,481 for paired outcomes, 39,370 and 40,759 for strict. The two traversals reproduce the following SHA-256 digests for 72 configurations per definition. In each entry the first value is the exception extremum, minimum on the main treatment and maximum for controls. The others are the *ordinary paired* fixed count and three local relaxed ceilings, irrespective of strict mode.

* Paired `015a4f95187ff333121d2c976a88509a58817eeefdecd505fe20aef760a51f99`
* Strict `99e9378a284bdf7269aa26f2994156e8bd9e1f6d52f3c0a07edf063ae9042876`

[The display reducer](exception_tables.py) also checks all 288 joint histogram summaries, starting hashes against the historical results, median and gate conventions, repair and loss identities, and a direct calculation of the relaxed ceilings. The source archive carries the exact incidence counts. Two-place display rounding can map a small nonzero rate to zero or an imperfect rate to 100 percent.
