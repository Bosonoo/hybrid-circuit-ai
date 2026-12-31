# TWOMATCH | Why two matchings suffice for a short certificate

31 December 2026 UTC. [Analysis plan](TWOMATCH.md) • [earlier reduction](SAMEORDER_PROOF.md) • [deleting complete patterns](SAMEORDER_PARTIAL.md)

The condition below is an equivalence for **a specified pair** on one rectangle. A positive minimum loss over an arbitrary family need not provide such a pair. We test for pairs directly.

## 1. When do two assignments disagree?

Fix two networks, one mask with its orientation, one scoring rule and one edited rectangle. A hit requires that both networks chose their respective taught answers. Each hit requires a strict comparison between the rank of a row donor and the rank of a column donor. A matching provides two row vertices and two column vertices. Edges, when present, run cyclically from the first row to the first column, to the second row, to the second column and back to the first row. Retain the incomplete patterns alone. Treat an assignment supplying four hits as empty on that rectangle. Each retained pattern is acyclic.

**Criterion.** Two matchings conflict if and only if one of the following holds on the retained hits.

1. Their two column donors agree, one matching succeeds on both cells of the first row, and the other succeeds on both cells of the second row.
2. Their two row donors agree, one succeeds on both cells of the first column, and the other succeeds on both cells of the second column.

A path through one row compares the shared column vertices in one direction. A path through the other row compares them in the reverse direction. This proves sufficiency. The argument with rows and columns exchanged is identical.

Conversely a conflict requires a directed cycle. Its length must be a multiple of four and the union has at most six arcs. Thus a shortest cycle has four arcs. If either pattern supplied three arcs or two opposite ones on the cycle it would contain all four donors. The hit status of any corner is a deterministic function of its two donors, its target and the fixed scoring rule. The fourth hit would therefore also be present and the pattern would have been removed. Hence each pattern supplies exactly two adjacent arcs, with shared endpoints. This gives one of the two alternatives. Both row donors must differ in the first case. Sharing an additional donor would force one of the patterns to be complete. Likewise both column donors differ in the second case. The alternatives are disjoint.

The proof needs deterministic local decisions. A response that changes with an unobserved choice elsewhere in the matching breaks this argument.

## 2. Counting every pair without constructing the pair graph

For common column pair f let a(f) and b(f) count retained matchings with a path through the first or second row respectively. They are disjoint at a given f. The first contribution is the sum of a(f)b(f). Add the corresponding quantity with the roles reversed. No factor two is needed. The endpoints of each unordered pair have different roles. A three-hit pattern can contribute to both types with different partners. Repeat across the six rectangles. The same two matchings can be counted again only on a different rectangle. The denominator is 6 times N(N−1)/2.

The direct subset counts products within a smaller group. For paths through opposite rows require that the two respective row donors use the same source column. These two donors can never occur in one legal matching. For column paths check the same source row. This subset is a sufficient test of incompatibility of the four selected donors. A zero here leaves open other reasons for failure to extend.

## 3. Lower bounds on the loss R

All quantities in this section concern **one rectangle at a time**. A shared order compares the two common column donors in only one direction. For each f at least min(a(f),b(f)) individual hits must be lost. Sum over f for a lower bound, because one retained matching has at most one path through a full row. Exchanging the roles gives another bound. Use the greater of the two. A single lost hit in a three-hit pattern could break both paths.

Here is a separate bound using only C, the number of conflicting unordered pairs, and D, the number of retained matchings supplying at least one two-edge path. Form the graph on these D matchings with one edge per conflicting pair. It is triangle-free. In a putative triangle two edges have the same type. Suppose both use row paths. All three matchings then have the same column donors. The third edge cannot be of the other type since that would require both column donors to differ. Within a given column pair the row conflict graph is bipartite. This excludes the triangle. The reverse case follows by symmetry.

Consequently 4C ≤ D² by Mantel's theorem. See [Zhao, 2023, Theorem 1.1.1](https://doi.org/10.1017/9781009310956). We give the extra step connecting this standard fact to losses. Any proposed explanation must lose a hit on a vertex cover of the conflict graph. If a cover has k ≤ D/2 vertices there are at most k(D−k) edges. Indeed, the complement is independent. Each inside edge rules out at least D−k incidences to the complement because its endpoints have no common neighbor. Each missing incidence can be charged by at most k−1 inside edges. The number missing is therefore at least the number of inside edges, proving the bound. With no inside edges the result is immediate, including k=0 or 1.

Thus R is at least the least integer j in [0, floor(D/2)] with j(D−j) ≥ C. Any cover larger than half already suffices for this lower bound. It is sharp for two opposite paths between the same endpoints with multiplicities x and y and no other constraints. Then D=x+y, C=xy and losing one hit on every occurrence of the less common path suffices. This is an assertion about weighted patterns. The earlier four-by-four example realizes x=y=1. Maximize all three lower bounds separately on each rectangle and sum the six results. Check those sums against the exact earlier costs where available.

## 4. Reproduction

Use CPython 3.13.14, NumPy 2.5.5, one numerical thread and assertions enabled. Work in the project directory with the saved decision tables. The first measurement used the additional write flag on the first pass only. On an existing archive all commands below preserve the records. FIRST and FRESH stand for the corresponding first elapsed times rounded up to whole seconds.

```text
python -I -B test_twomatch.py
python -I -B -u twomatch.py --original
python -I -B -u twomatch.py --original --reverse --elapsed FIRST
python -I -B -u twomatch.py
python -I -B -u twomatch.py --reverse --elapsed FRESH
```

[First pass](twomatch_count.py) intersects bit sets from a complete matching traversal. [Second pass](twomatch_check.py) pins four choices and counts completions by deleting their rows and columns. It processes the transpose, makes the opposite traversal choices, uses a separately reconstructed decision array and sums products of individual pattern multiplicities. The two passes use the same input records. The [runner](twomatch.py) also checks the older histograms of complete rectangles. [Ranks](twomatch_rank.py) are one-based in increasing row degree, then increasing row index and column choice. Within each positive main rectangle choose the first path type, shared donor pair and local pattern in sorted order, extend both to full matchings using augmenting paths and recover their ranks by counting earlier branches. Verify both individual patterns and their union by source stripping on the graph itself.

The six [test groups](test_twomatch.py) passed before measuring full pair counts. They include every one of the 65,536 binary local truth tables for the four-by-four example with four matchings, small irregular graphs checked by permutations, direct pair tests for cycles, exact order loss on small cases, ambiguous labels, ordering direction, bounds at all attainable small edge counts and multiplicities exceeding 32 bits. An initial input-format check tried decoding an entire concatenated decision string under a single punctuation schedule. Each stripe actually restarts the punctuation. Validation now uses the original per-stripe checks and the full string digest. The punctuation mismatch and the earlier exploratory diagonal assertion stopped before the corresponding counts. No saved decision changed.
