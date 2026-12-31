# BICOLOR | Do separate donor scores suffice?

31 December 2026 UTC. Secondary test of [RULEPATCHR](RULEPATCHR.md). Frozen after seeing the table and mask identifiers, while training, before inspection of any new accuracy, output or curve. Only the prior [RULEPATCH findings](RULEPATCH_AUDIT.md) and the new design and examiner checks are known. This extra question changes none of those endpoints. The reason for it is a limitation of the experiment itself.

## A genuine ambiguity

Each exceptional cell has a different row and a different column. From the row alone, a lookup table can give the appropriate exception on the entire exception panel. It need never consult the column. A similar shortcut works in the other direction. This remains true even for perfect recovery under every common source assignment. Here we ask whether one can fit the **exception and surrounding correct ordinary decisions together** using arbitrary contributions from two sources that add at the output.

Fix a table, initialization, orientation, decay setting, version and perfect matching. Let e(r) be the assigned source incident to row r, and f(c) the assigned source incident to column c. Allow a separate score for every symbol y,

~~~text
score_y(r,c) = A_y(e(r)) + B_y(f(c)).
~~~

The two functions are unrestricted. They may see their entire respective inputs and even depend on which full matching was chosen and which trained system is evaluated. Ties do not win. A bias fits in either summand. Both a row-only table and a linear readout on concatenated independent features are special cases. One counterexample works against all such scores, but only on the outputs actually constrained by it. It cannot show that the implementation had to follow any particular algorithm.

## A certificate involving the exceptional answer

Use a paired fixed success i counted by F in the original plan. In one fitted version consider a simple cycle in the row-column graph. It must include i exactly once and otherwise use **only the 277 unchanged practice cells**. The target symbols along the cycle must alternate between the taught exception label a and one different symbol b. Require each of the ordinary cells to be correct **in this version under every legal assignment**. No held answers, other special cells, or ties can help. Only the pivot must be fixed in both versions. The same cycle must work for all matchings, even if the score functions are refitted for each.

An additive difference A_a−A_b plus B_a−B_b has the same sum over the a and b edges, since both visit each vertex exactly once. But the sum over the a edges must be positive and the sum over the b edges negative. Hence no such scores suffice. If the pivot is removed, those particular alternating comparisons form a path and are consistent. The cycle is a local obstruction that includes the exceptional comparison. Correct ordinary answers elsewhere may furnish additional obstructions.

## Recorded comparisons

Use the 8,000-update endpoint on the three new tables crossed with three new initializations. Examine all 36 conditions per table and start. In each version count the distinct paired fixed pivots with at least one qualifying cycle. Denote these counts by L and R. Give their union, their intersection and F, all out of 23. Count a pivot at most once per version. Cycles need not use the same competitor or ordinary cells across versions.

* The secondary prediction is at least one such pivot in **each version of each of the nine main pairs**, i.e. min(L,R) at least one in all nine. A single missing witness fails it.
* The stronger version asks for an intersection of at least one in all nine. Report how many comparisons meet it, including zeroes. Report the number of distinct qualifying cycles and shortest lengths. A nonempty union in every pair is a separate weaker description.
* Return the counts for all controls. Count the number of cycles available from geometry and assigned labels before asking whether a model gets them right. A zero there is a limitation of the panel. It stays a failure. No claim that every trained decision must be additive if this test fails. We are testing only a particular sufficient obstruction.

## How to check the search

In latent coordinates the clean rule is addition modulo 23. For a pivot with clean symbol u and changed symbol a, any cycle of length 2s with only this one exception has s ordinary b edges and s−1 ordinary a edges. Summing clean symbols along alternate edges gives

~~~text
s (b − a) = u − a   (mod 23).
~~~

For 2 ≤ s ≤ 22 this forces exactly one candidate b for each length. Starting at the pivot row, the next ordinary b edge is forced, then an a edge is forced, and so on. Each two-edge step shifts rows by a−b, a nonzero residue, so the orbit has no premature repetition. Closure is at the pivot column. There is no solution at s=23. In a full table with one exception this gives one cycle per indicated length. In the actual partial table the other cells must be available, correct and outside the other 22 altered sites.

Generate the candidates geometrically and check against a separate alternating-path search using the actual label matrix, including noncanonical symbol orders. Independently establish ordinary correctness by extending pairs of donor edges to full matchings and by positive completion counts. Test small prime tables against brute force, compare reversed and forward traversals, publish finite witnesses and retain all failures. Use only public decisions. Allow up to 60 minutes for both full traversals, CPU only, no new fits or services, 100 MiB of added files and the 17 GiB free-space safeguard. Incomplete work gets no score. The evidence is secondary to the original comparison.

The underlying cancellation argument and perfect cyclic factorization are standard. The proposed use concerns the effect of an isolated changed label on the interventions the measured networks actually answer correctly. This test does not assume that the networks are linear.
