# PIVOTFRAME | Which changed answers have stable neighbours?

31 December 2026 UTC. Secondary analysis of [RULEPATCHR](RULEPATCHR.md). Specified after the geometry of the [alternating-cycle test](BICOLOR_CHECKS.md) was known and while training, before inspecting any training curves, outcomes, predictions or counts of these frames on the new fits. No model training or change to the two existing tests. Treat the hypotheses as secondary even when the primary test succeeds.

## Reason for the test

Each trained exception has a unique row and a unique column. Perfect accuracy on those questions alone could be explained by a table using only one of the two inputs. The alternating-cycle check is stronger in a different direction. It requires ordinary and exceptional symbols to coincide at certain corners and is severely limited by which questions were taught. Here we ask for **five distinct output symbols** over four addresses in two copies. It permits a test of the two individual sources without testing additivity.

## Definition

Keep the 8,000-update states, every source matching and all 36 conditions. For a particular table, start and condition form the two sets below.

* E contains all changed cells that are correct in both versions for **every** legal source matching, each giving its own altered symbol. Its size is F in the original analysis.
* C contains all unchanged practice cells that are correct in both versions for **every** legal matching. Its maximum size is 277.

For each pivot (r,c) in E choose one other row s and one other column d. Require all three cells (r,d), (s,c) and (s,d) to be in C. Their three labels and the two assigned labels at the pivot must be pairwise distinct. Call these four addresses a frame. The same frame must work for every matching, though the matching can change the actual vectors. A pivot with at least one frame counts once toward J. Repeat with the three extra corners required only to be ordinary practice cells with the right **teachings**, ignoring the model, to obtain the geometric opportunities for each of the 23 pivots. Count zeros. Record separately how many pivots in E have suitable neighbours in just the row and column, as defined below.

For the weaker check H, require only the two side neighbours, with four pairwise distinct symbols across the two assigned pivot labels and the two side labels. Ignore the original pivot label. The opposite corner is unconstrained. Then J ≤ H ≤ F. If either check succeeds, a row-only or column-only function cannot reproduce this local pattern of decisions on a given fixed matching. It does not rule out a row lookup conditioned on whether the input is exceptional, an additive score, memorization or an addressing shortcut using both sources. The [cycle test](BICOLOR.md) separately examines additive scores.

## Quantifiers and decision

1. The principal prediction of this follow-up is **J = F and F positive at each of the nine main table-start comparisons**. A single missing pivot fails. Also report H. Require the actual denominator, the geometrically available pivots and all misses. No threshold after restricting to available cases. This analysis does not change the controls' maxima or any pass criterion in RULEPATCHR.
2. A stronger distinct replication question concerns starts. Intersect E across the three starts on each table. Independently intersect C. Compute J on the intersections. Predict at least one **identical pivot and identical three other cells** on each of the three main tables. The same matching need not be used across starts because all must work. Count each common pivot only once. This comparison does not require J to equal the full intersection of the exceptional sets.
3. Retain the scores for the 35 controls, all main and control witnesses or finite counts, the geometry alone, and the failed comparisons. Do not use a test on the number of assignments, cells or overlapping rectangles as if these were independent replications.

Compare direct coordinate enumeration to an independent method starting from candidate opposite corners. Cross-check paired invariants against the published individual exception counts and use the two independently checked donor supports. Use small synthetic examples including a missing fourth corner, a repeated symbol, different neighbours across starts, ties and absent geometry. Reverse traversal in a fresh process, require exact equality and do not count verification as new trials. Use local CPU and public data only. Limit to one hour for both scoring traversals, 60 MiB new evidence and the existing 17 GiB free-space safeguard. No paid compute or device access.
