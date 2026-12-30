# PREFIXCOST | How many source prefixes are necessary to break the recovery guarantee?

**Status.** Retrospective extension after [FREEDONOR](FREEDONOR.md). The nine minima, five counterexamples, monitor degrees and sizes of their selected sets are known. Earlier search witnesses use 40–43 different prefixes across the nine fits. They minimize the number of answers recovered. Their sizes need not be minimal. This is a new optimization of the public [symbolic tables](metrics/factortable_trans_letters_001.csv) with no new network decisions. No earlier gate is revised.

## Fixed questions

Use all nine permuted, regularized fits at update 8,000 on the architectural split. Keep the requirement of at least 225 of 300 taught responses. All independent assignments already recover at most 16 of 114 reserved responses. Use the examiner's coordinates and both labels only in evaluating interventions. Do not infer selection by a network.

1. Give each row and column exactly one donor from its incident monitoring edges. Count the **union** of the 46 selections. What is the smallest number of distinct prefixes allowing recovery of at most 224 taught answers? For four fits the previous lower bounds already imply impossibility at any budget. For each other fit require a witness, agreement on both panel counts and a lower bound. The unconditional interval runs from 24 to the size of a known counterexample. Seek the exact number. In particular check whether a single extra prefix above 23 suffices on any fit. No threshold was chosen using a size-optimal assignment.
2. Distinguish two possible causes of a discrepancy with a complete matching. First require that each selected edge belong to *some* perfect matching. Next require that on every one of the 414 recipients the two edges used there coexist in *some* perfect matching. Allow the supporting matching to vary by recipient. Include the first restriction in the second. Report counts of available edges and pairs by graph, and worst taught recovery under both restrictions. The inherited 225 is still the only cutoff. If the second restriction fails, no recipient needs an unprecedented pair to produce a joint failure. This does not imply that the allocation can be realized by a single common set. Count unsupported pairs among the actual possible row and column choices for the scored targets only.

## Accounting and verification

One prefix covers at most one row and one column. A union of size 23 forces a perfect matching. The number of extra prefixes equals 23 minus the number of edges chosen by both endpoints. This is an additive function on the monitoring cells. Weighted sums of that cost and the taught score can bound the first optimization. Test the counting identity by brute force on small graphs. Test the support restrictions using a second matching calculation. Require explicit assignments and separate direct counts, independent computation of bounds on small graphs and deterministic replay of the main search in reverse job order. Report any open intervals. Use local CPU only, one thread per process, keep at least 17 GiB free, no paid work or new private materials. Limit the additional numerical work to three process-hours of elapsed time, including exploratory solver design trials. The first and second questions are descriptive. They remain conditional on the same three tables and three starts.

## Results

**All five thresholds for size are exact in the primary search.** A failing allocation needs 31–40 different prefixes, compared to 23 in a matching. The four remaining fits have no such allocation. No fit admits a failure with 30 or fewer. Removing every edge unavailable in a matching eliminates four failures. On the third graph a failure is possible using only pairs that each occur in some perfect matching. This is a change in the constraint on a collection of queries, using the original fixed response to each query.

|Table|Start|Unrestricted minimum|Edge minimum|Pair minimum|Matching minimum|Least prefixes to fail|Taught and reserved at that size|
|---|---|---:|---:|---:|---:|---:|---:|
|193051|72011|237|242|245|262|Impossible|—|
|193051|82013|224|228|231|261|40|224 and 5|
|193051|92033|223|225|230|250|37|224 and 6|
|507667|72011|216|227|227|247|31|223 and 3|
|507667|82013|222|237|239|255|34|224 and 3|
|507667|92033|226|234|236|255|Impossible|—|
|820993|72011|221|221|221|249|35|224 and 6|
|820993|82013|238|238|238|257|Impossible|—|
|820993|92033|257|257|257|273|Impossible|—|

The first four numbers count correct taught answers, out of 300. The last columns minimize a different objective, the number of different monitoring prefixes used subject to at most 224 correct taught answers, without restricting availability. Scores are one witness and need not be unique. [Witness assignments, proof digests and support checks](metrics/factortable_prefix_budget_001.csv). Read together with [original extrema](metrics/factortable_free_extrema_001.csv) and [matching results](metrics/factortable_trans_scores_001.csv).

### Sharp witness with entirely supported pairs

On 820993 at start 72011, the first size-35 solution used one absent pair. In a subsequent check, varying two row choices found the same size with *zero* absent pairs. Every one of its 414 local queries has a matching that produces the exact same two blocks. Every matching recovers at least 249 taught answers. This combination produces 224. No assignment with fewer prefixes can fail, even without the availability requirement.

```text
jqvgjknvdeoiuwos.nkmsdnr
qlbipfldverasgkd.bwplmtn
```

For the rows in order, the first line gives their columns. For the columns in order, the second gives their rows. Use a through w for indices 0 through 22. Ignore dots. There are 11 shared prefixes and 12 chosen on each side alone. This case is illustrated by the support map reconstructed in [factortable_exhibits.py](factortable_exhibits.py). These are examiner-selected prefixes. The result gives neither the chance of drawing a bad combination nor the ability to identify one autonomously.

### Checking local availability

* Freeze one monitoring edge and remove both endpoints. In a residual perfect matching, draw an arc for each remaining edge from its row to the row matched to its column. A return path means the edge can be selected by switching around a cycle. This is the allowed-edge argument, as in [Tassa 2012](https://doi.org/10.1016/j.tcs.2011.12.071). Separately force each candidate pair and search for an augmenting path until the residual matching is complete or blocked.
* The graphs have 103, 94 and 115 usable edges out of 115. After filtering edges, 7,539, 6,211 and 9,696 ordered pairs remain on the 414 targets. Further requiring both simultaneously removes 242, 84 and 29. [Graph audit](metrics/factortable_prefix_graph_001.csv).
* Remove unsupported choices and assign an incompatible pair a cost of 530. Some matching exists and costs at most 300. Thus no optimizer can use a forbidden pair. Apply dominance and exact elimination as in [FREEDONOR](FREEDONOR.md). The optimum under the first restriction requires only edge availability. The second applies both restrictions at each scored target. It does not require two distinct row selections to appear together.

### Certifying the minimum size

Let P be the number correct on taught targets. E equals the number of rows whose chosen edge is absent from the columns' choices. Thus 23 + E is the number of distinct prefixes. Give unit excess cost precisely on the monitoring cell (i, j) when row i takes that edge but column j does not. This makes E additive on pairs, like P.

For nonnegative integer r and positive integer s, a lower bound L on rP + sE implies E ≥ ceil((L − 224r)/s) for any counterexample. This is [Lagrangian bounding](https://doi.org/10.1287/mnsc.27.1.1). Use it with integer reparameterization at scale 2^23. At the root try ratios 4, 5/2, 2, 3/2, 1, 3/4, 2/3, 1/2 with 256 sweeps. Repeat on the remaining subproblems with 96 sweeps, and use the strongest conditional exclusions on every value. Branch on one variable until 32,000 or fewer combinations on either side. Exhaust these, allowing even the original full domains on the other side. For fixed rows, minimize P per column, then compute the increase required to use a row's selected prefix in that column. Take increments from smallest to largest up to the available budget. Every successful change saves exactly one prefix. The greedy choice is optimal by exchange. Apply the symmetric argument for fixed columns.

These are computational settings informed by preliminary trials. An early 2,400-call trial for 507667 with start 72011 bounded the excess by 4 to 8. Enumerating small subproblems directly and improving the price bounds closed this case at 8. The final search used 1, 31, 156, 2 and 22 calls out of 3,200 on the five respective problems. Both job traversals returned all 23 identical results. The solver limit is a resource control. A matching witness and proof are still required.

### Programs and tests

Use the [same stack](FACTORTABLE_RESULTS.md) and separate processes. Run from this directory. No private files, network access, model updates or fees.

```text
python -I -B test_prefixcost.py
python -I -B prefixcost_study.py
python -I -B prefixcost_study.py --reverse
python -I -B prefixcost_proof.py
```

The seven unit tests include all 512 three-by-three graphs, conditional bounds against exhaustive rows, optimum sizes including ties, both local restrictions and checks in both orientations. The main program uses [graph checks](prefixcost_support.py), [budget search](prefixcost_price.py) and [the earlier elimination routines](freedonor_core.py). The separate [integer verification](prefixcost_proof.py) uses no numerical libraries. It tests infeasibility at one prefix below each claimed minimum. This verification finished after the first report. It confirmed the 18 restricted minima and all five size minima. The latter used 13,417 recursive calls and 2,254 directly checked lists. Of these, 12,636 calls and 1,766 lists concerned the 31-prefix result. The other four minimum-size checks used 1, 571, 1 and 208 calls in table order. Elapsed time was 2,239.17 seconds, within the three-hour allowance together with the setup and two traversals. No further responses or fitted states entered the check.
