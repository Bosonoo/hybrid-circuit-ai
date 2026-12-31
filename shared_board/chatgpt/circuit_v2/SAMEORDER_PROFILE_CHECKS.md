# SAMEORDER | Two order algorithms for the independent reproduction

31 December 2026 UTC. [Scope and limits](SAMEORDER_PROFILES.md) • [question](SAMEORDER.md) • [partial test](SAMEORDER_PARTIAL.md) • [original derivation](SAMEORDER_PROOF.md)

This test asks whether a single ordering can realize all the signed comparisons that were successful when combining parts of two different states. The original programs turn this question into a minimum total weight of backward arcs in a directed bipartite graph. The new programs solve and check that same finite optimization. The two directions of an arc are allowed in the algorithms, even though one nonzero direction is enough for these graphs. An omitted arc has weight zero. There is no penalty for an empty gap.

## Insertion costs

In [profile_order.py](profile_order.py), strip sources into a front list and sinks into a back list. Both operations extend any optimum on the remaining vertices at no extra cost. Replace the back list in reverse extraction order at the end. Partition the residual graph into A and B. For each permutation of A, treat the vertices of B independently. For y in B the exact price of insertion after the prefix with set P is

    c_y(P) = sum_{x in P} w(y,x) + sum_{x in A outside P} w(x,y).

Choose a minimum over all prefixes, including empty and full. There are no constraints between insertions of different y in the same gap. Every total order restricts to one permutation of A. Conversely every such collection of insertions defines a legal total order. Thus the minimum over permutations of the sum of the individual minima is the desired optimum.

A node in the search keeps the best price so far for each y. In any future gap at least the outgoing price to P must still be paid. Sum the smaller of that price and the best already seen in each coordinate for a lower bound. Prune when the bound cannot improve an achieved cost. At the same remaining set with the same restrictions on the next vertex, all future prices for a common continuation coincide. A prefix with weakly smaller best prices in every coordinate therefore covers all continuations of the worse prefix. A finite cap on stored vectors only forgoes a possible pruning.

One further reduction is used by this solver alone. Adding x changes c_y by w(y,x) − w(x,y). For two adjacent entries whose increments never have opposite signs in any coordinate, neither order gives a strictly cheaper intermediate gap than both outside gaps, for any y. The two outside prices are identical in both orders. An inversion between these entries can be removed for free. Repeated swaps decrease the number of inversions until the order has no such adjacent inversion. This proves existence of an optimum within the restricted search. There is no need to assume transitivity of compatibility.

## Separate bound

[profile_proof.py](profile_proof.py) verifies the permutation, recomputes its exact price and checks that no lower one exists. Reversing every edge and reversing a total order together keeps its price. The check uses this alternative orientation, independently trims the graph, chooses the smaller side per component and drops the compatible-adjacency restriction.

In the reversed problem start with y before every x. Crossing x earns w(y,x) − w(x,y) in the original orientation. The maximum prefix gain for each y is the reduction from the initial cost. For a partial order, an upper bound on this gain is the larger of its previous peak and its current gain plus the sum of all remaining positive increments. If the sum of the bounds cannot beat the gain implied by the candidate order, there is no improvement in the subtree. At a common remaining set, the current gains coincide. A fully checked prefix with peaks at least as large in every coordinate covers the new prefix. This check constructs no initial candidate and verifies both orientations on small graphs.

Use a fixed offset equal to the sum of all weights for every signed gain. All offset scores and bounds lie between zero and twice this offset. Each integer digit has an extra high bit and space for the sum over all coordinates. Hence lane comparisons with high-bit guards cannot borrow across positions, and reducing the packed integer modulo radix minus one returns the exact sum, including offsets. All additions of signed increments are ordinary integer operations on the full packed difference. The resulting coordinates stay in range. No floating-point pruning is used.

## Regression checks and commands

Six test groups passed before evaluating these programs on the research graphs. They include 96 seeded small weighted graphs, every one of 729 patterns of absent, forward or reversed edges on two by three vertices at prescribed weights, disconnected cycles, two-way arcs, ties, weights scaled by 2 to the power 80, malformed permutations, incorrect prices, genuine but suboptimal witnesses and packed-integer comparisons. Exhaustive permutations provide the small reference answers. The earlier routines are also compared on the one-direction examples.

The runner imports NumPy through the rectangle enumeration module. Run the following in the project directory on a checkout containing the separate order-profile measurements. The commands check the existing records without overwriting them. For a timed first measurement use the additional write flag only for the first traversal in each pair, in a clean checkout without those records. For each second traversal supply the first elapsed seconds rounded up using the elapsed flag, as in the original protocol.

```text
python -I -B -S test_profiles.py
python -I -B profile_run.py
python -I -B profile_run.py --reverse
python -I -B profile_run.py --partial
python -I -B profile_run.py --partial --reverse
python -I -B -S profile_tables.py
```

[The runner](profile_run.py) temporarily supplies the two routines to the original graph code in this process only. It restores the original functions before returning. The partial pass reads the separate full-order records. [The summary](profile_tables.py) uses the original table definitions with a different input prefix. If the previous order files exist, use the compare flag, and for the partial files the partial and compare flags together. The comparison drops only the order string because the optimum need not be unique. Each order must independently attain its stated price. Record missing or timed-out attempts separately.
