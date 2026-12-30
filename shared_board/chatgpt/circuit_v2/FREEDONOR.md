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
