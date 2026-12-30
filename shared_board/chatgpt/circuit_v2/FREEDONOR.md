# FREEDONOR | Worst-case reuse after relaxing one-to-one assignments

**Scope and chronology.** Exploratory follow-up, specified after seeing the full [matching distributions](FACTORTABLE_RESULTS.md), their margins and the monitor graph degrees. All neural evidence is already public. No new fitting or choice of partitions, donor networks or donor labels. This tests a stronger assertion on the *same* three tables and nine starts per condition. It is not a fresh prediction of the [TRANSVERSAL](TRANSVERSAL.md) finding.

## Assignments

Each of the 23 rows independently takes its row block from one of the 115 monitor prefixes incident to that row. Each of the 23 columns independently takes its column block from one of the monitor prefixes incident to that column. The receiver uses the two chosen blocks followed by the fixed third input, exactly as before. Unlike a perfect matching, each prefix can supply zero blocks, one block, or both. There is no requirement for paired row and column choices, even though a common assignment must still serve every evaluated target. No monitor cell is itself a target. The choices count is the product of all 46 positive degrees, above 10^30 on every draw. No assumption of independent observations.

## Fixed comparisons

The threshold question is whether **every one of the nine regularized shuffled fits at step 8,000** has, over *all* independent assignments, at least 225/300 correct practice answers and at most 17/114 correct reserved answers. The cutoffs are inherited from the ≥75% and ≤15% rule in TRANSVERSAL. As stronger specificity checks, require for each fit that its lower bound on practice recovery exceeds the *upper bound* under no decay with the same physical split by ≥40 percentage points, and under the fixed random split with decay by ≥30 points. These separate extrema allow the controls different, favourable assignments. Failure to establish a numerical condition does not prove that the condition fails. Report counterexamples separately from inconclusive bounds.

Report each fit at both 8,000 and 32,000 for both structured and shuffled labels with and without decay and both physical and random splits. Show extrema, attainable assignments and certificate gaps for both panels. For the structured decayed fits at 32,000, report how often the ≥90%/≥90% conjunction holds for all assignments. No gate changes for earlier tests, no assumption of exact optimality when a witness fails to meet the bound.

## Verification

Use the public 115-by-115 prediction arrays. For each panel and direction form a pairwise integer objective on the 46 choices. A valid lower bound is obtained by moving any integer costs from edges to their endpoints without changing the objective for a complete assignment, minimizing each local term separately and rounding up after dividing by the common positive scale. Upper bounds use the complementary objective. Exact elimination of variables, reduction by dominance or certified subcases may tighten this. No statistical extrapolation from a subset of assignments. Save portable certificates or deterministic regeneration, verify using integer arithmetic and score each proposed witness directly. Test on tiny artificial tables by brute force. Reverse the job order and cross-check the previous matching intervals. Keep all 144 conditions. Stop on any discrepancy.

Maximum three additional local single-thread process hours for grading and replay together, ≤150 MiB new files and ≥17 GiB available. No third-party software installs, compute purchases, new model probes, network use for grading or private data. Use existing NumPy and Python. The generic optimization bound is established methodology. Any empirical observation is limited to this archive.

## Results of the initial search

The stronger joint condition **failed**. The earlier [all-matching result](FACTORTABLE_RESULTS.md) remains intact. These are worst-case counts on fixed finite tables. The C column allows different pairs for different recipients even within the same row. I fixes one component per coordinate independently. M requires a perfect matching of both sides. C was added as a descriptive check after I was specified. All totals use the permuted-label arm with decay, the physical partition, and update 8,000 unless a competitor is indicated.

|Draw|Start|Least taught C|Least taught I|Least taught M|Most reserved M|Most reserved I|Most reserved C|Best I no decay|Best I random split|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|193051|72011|202|237|262|11|16|19|90|116|
|193051|82013|175|224|261|10|13|16|108|128|
|193051|92033|170|223|250|7|8|8|94|128|
|507667|72011|152|216|247|7|13|13|79|110|
|507667|82013|172|222|255|8|9|10|96|114|
|507667|92033|176|226|255|8|11|13|97|120|
|820993|72011|166|221|249|13|13|16|90|113|
|820993|82013|192|238|257|10|13|17|103|132|
|820993|92033|230|257|273|13|16|17|102|117|

* Four of nine fits retain ≥225 taught and ≤17 reserved for every independent assignment. All nine stay below the reserved cap. The two extrema can be realized on different assignments. For example the 216/300 minimum on the second table at start 72011 comes with 3/114 on reserved questions. A different assignment gives 264 and 13. The score of the no-decay comparison in the last two columns is a taught maximum, as is the score on the fixed random split with decay.
* The ≥120 answer advantage over no decay fails on the first table and second start. The measured advantage there is 116. All nine gaps over the random split reach the ≥90 requirement, the smallest being 95. At 32,000, six of the nine permuted fits meet both independent limits, and six of nine structured fits guarantee at least 90% on each panel, against eight under the matching requirement. See [decisions and gaps](metrics/factortable_free_tests_001.csv).
* [All intervals](metrics/factortable_free_scores_001.csv), [576 witnesses](metrics/factortable_free_extrema_001.csv), [cell limits and separate checks](metrics/factortable_free_cells_001.csv). Initial search gave exact extrema in 568 of 576 cases. The eight open intervals were maxima of taught recovery for the random split with decay. No primary decision depends on an unresolved extremum. The stronger result fails by attained counterexamples. No threshold was lowered.

### How to read the certificates

Treat the two axes as a bipartite pairwise cost problem, one term per scored target. Minimize the number correct for a minimum, minimize errors for a maximum. The binary cost for a non-target is zero. Remove an option when a substitute never increases cost, with a consistent tie preference. Absorb separable terms. Use exact elimination when greedy buckets fit within 2^20 entries. On harder subproblems move integer costs between edges and endpoints, round the lower bound on the objective upward, condition on each choice, and search possible improvements. A sum of local minima is a valid lower bound because the reparameterization preserves each complete sum. The relevant established methods include [Goldstein 1994](https://doi.org/10.1016/S0006-3495(94)80923-3), [Dechter 1999](https://doi.org/10.1016/S0004-3702(99)00059-4) and [Werner 2007](https://doi.org/10.1109/TPAMI.2007.1036).

Use scale 2^25 and up to 32 sweeps. The initial node limits are 2,200 on the 18 comparison maxima in the primary test and 480 elsewhere. Preliminary runs with smaller limits informed these computational choices. The proof hash is a deterministic regeneration check, not a substitute for running the verifier. Witness fields rows and cols use a through w for 0 through 22 with a dot after 16. In rows, letter i gives the selected column for row i. In cols, letter j gives the selected row for column j. Use the incident monitor prefix at each such coordinate. For each target concatenate the prescribed halves and consult the ordered-pair response in [the monitor grid](metrics/factortable_trans_letters_001.csv) and its remaining three parts. No witness needs recomputation of hidden states.

A separate plain-Python search uses the other tie order, one replacement at a time and direct summation bounds with no solver dependency. Condition on the choices for a few rows. For each column minimize over its choices, allowing unassigned rows to optimize separately within that column. This gives a lower bound, exact once all rows are assigned. Interchange sides when advantageous. The independent check agreed on all 18 main extrema, reconstructed 576 witnesses and also counted robust cells. The nine unit tests include exhaustive small instances, conditional bounds and a frustrated four-edge square with a strict initial relaxation gap.

### Replay

From this directory, with the [reference stack](FACTORTABLE_RESULTS.md), run the following in separate processes. The second command repeats every optimization in reverse **job** order. The third uses no NumPy. Commands without `--write` cannot replace the published results.

```text
python -I -B freedonor_grade.py
python -I -B freedonor_grade.py --reverse
python -I -B freedonor_verify.py
python -I -B -c "import os,sys,unittest;sys.path.insert(0,os.getcwd());unittest.main(module=None)" test_freedonor
```

### Further search on the eight incomplete intervals

After recording these initial intervals, keep all decisions and refine just the eight unresolved maxima. Reuse the same implementation, sweeps and order. Raise the node cap to 9,100 for these cases only. Intersect bounds with the earlier intervals, retain the original table, and run the extended checks in both job orders within the same cost ceiling. The script is [freedonor_refine.py](freedonor_refine.py). No model is retrained or queried.

### Extended results

The [eight additional searches](metrics/factortable_free_extra_001.csv) closed all eight initial intervals. All **576** extrema are now certified, with the initial partial answers retained. In seven cases the original lower witness for a maximum was tight. For table 507667, start 92033, cyclic training with decay, random split, 32,000 steps, the original interval 113–131 closed at 114. That search needed 6,714 of 9,100 allowed nodes. This changed no primary decision. The extended forward run took 541 seconds and the reverse run 564 seconds. They agreed. Run the following after the first searches. Use separate processes.

```text
python -I -B freedonor_refine.py
python -I -B freedonor_refine.py --reverse
```

The [source budget analysis](PREFIXCOST.md) asks why relaxing the global constraint matters. Unavailable edges are necessary for four failures but not the fifth.
