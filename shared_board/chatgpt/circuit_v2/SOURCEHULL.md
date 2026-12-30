# SOURCEHULL | Does the first message rule out the extreme cases?

Locked 2026-12-30 06:08:27 UTC. Secondary study for the read timing article. [WORDCOVER](WORDCOVER.md) already found an unbounded ratio over general categorical banks for every original name and interruption. [SPELLRANGE](SPELLRANGE.md) instead fixed the measured old bank. Here fix **both texts** and vary only the convex weights with which the first text enters the old bank. No experimental outcome for the new restriction has been computed. The other prospective study [COUNTERNAMES](COUNTERNAMES.md) is running separately. Neither depends on the other.

## Endpoint

Use the 144 original name and assigned interruption pairs. No score-based screening. Verify the name placement, first-message dictionary and interruption match across both role orders and the public [word codes](metrics/wordcover_dictionary_001.csv). Use the exact case-insensitive six-letter input with stop padding through the target stop. Include the target from the first line. Keep any other incoming and old words, including function words. Histories and fits repeating the same pair do not add independent draws.

Keep 32 memory rows and all other hypotheses of the unit-gain compulsory uniform replacement comparison in [COATTAIN](COATTAIN.md). Restrict each old column independently to the convex hull of the **old** target-minus-rival word vectors and the zero vector. This is a relaxation of the first update with blank initial state. It does not impose the learned gates, a common neural parameter setting or the same old bank for different targets.

Compute the exact supremum of adaptive over precommitted critical fraction on this hull with initially positive best margin. Distinguish factor one, finite strictly above one, infinite, and unresolved. Predict at least 72 finite and at least one strictly larger than one (including infinity). Record the complete distribution even on a miss. Keep the previous unrestricted and realized measurements separate. Check all 1,691 eligible trained ratios against the new bound, reporting numerical discrepancies rather than fitting the statement to them. Stored binary scores need not belong exactly to the old-word hull after rounding.

## Planned method

Let C contain old columns, h be an incoming rival-minus-target word vector and H the coordinatewise maximum. For each h take the vertices of the nonnegative coefficients a with Ca ≥ h. Select one per h, take d(h) = Ca, then maximize H·x subject to x ≥ 0 and d(h)·x ≤ 1 for all h. Maximize over vertex choices, using exact branch bounds where possible. Include rays when appropriate.

Why this objective? Divide a static optimal multiplier by the adaptive price in the dual problems of [COATTAIN](COATTAIN.md). For each h an adaptive covering solution gives an old conic combination dominating h and costing at most one at that normalized multiplier. The cheapest combination can be chosen at a vertex. This bounds the factor above. Conversely use one old row per h proportional to its selected d(h) and a further sufficiently weak target row to ensure positive margin. Let the common row scale decrease to zero. This requires at most one more row than there are incoming words and establishes sharpness even for finite witnesses on an unbounded ray.

## Checks and limits

Use rational arithmetic. Include exact tests on exhaustively enumerated small dictionaries against an independent vertex calculation and the full Cartesian product of vertex choices. For finite answers, verify optimality by exact primal and dual certificates at the covering search leaves. On infinite answers require a checked nonnegative ray. Verify constructively that finite approaching examples or increasingly large ratios can be obtained, without requiring representability by a specific fitted reader. Repeat with inverted traversal in a fresh process. Keep the identity of all censored inputs. No new fit, external materials, physical devices or costs. One low-priority CPU thread. Allow up to two hours combined for the two data traversals, 200 MiB of new files, 17 GiB free locally. No approximating an unfinished supremum by a maximum found so far.

## Sharp bound for a prescribed old vocabulary

Write C for the matrix whose columns are the old target-minus-rival word vectors. One column is all ones since the answer occurs in the first line. Write the finite set of incoming **rival-minus-target** harms as W, and H for their coordinatewise maximum. At least one entry of H is positive. A query belongs to the simplex and is the same through the first stop. The old bank D is now restricted to independently chosen columns in conv(0,C), with an initially feasible strict read. The [two prices](COATTAIN.md) are

```text
F = max { H'x  : x ≥ 0, D'x ≤ 1 }
A = max over h in W of max { h'x  : x ≥ 0, D'x ≤ 1 }.
```

The ratio of critical fractions is (1+F)/(1+A). Form the pointed polyhedron P(h) = {a ≥ 0, Ca ≥ h}, choose one vertex a(h) per h, and write d(h) = Ca(h). Then with at least |W|+1 rows the **supremum** of that ratio over D equals

```text
M = max over vertex choices of sup { H'x : x ≥ 0, d(h)'x ≤ 1 for every h }.
```

For fewer rows this remains an upper bound. The result is about freely chosen old mixtures from that account. A neural network may realize a much smaller set.

**Upper bound.** At the maximizing x for F let z = x/A. By LP duality each h can be covered by a combination Dy ≥ h with y ≥ 0 and sum(y) ≤ A. Thus Dy = Ca for some a in P(h) and z'Ca ≤ 1. Minimizing this cost on P(h) gives a vertex since z ≥ 0 ensures a lower bound of z'h, the target column ensures feasibility, and the polyhedron contains no lines. The choices for all h admit z, hence M ≥ F/A ≥ (1+F)/(1+A).

**Sharpness.** For any finite feasible point z and its chosen vertices, take columns ρd(h) and ρb times the target column with b positive, at most one and small enough that b sum(z) ≤ 1. Take ρ small enough to put all columns in the old hull and duplicate columns if needed. The target row guarantees a strictly positive old margin. Now z/ρ certifies F ≥ H'z/ρ. Each h has a single covering column at cost 1/ρ, so A ≤ 1/ρ. The resulting ratio is at least (ρ+H'z)/(ρ+1). Send ρ to zero, using a fresh b for each finite point on any unbounded ray.

**Example.** Use target AA with two binary slots and incoming AB and BA. With only AA in the first line M = 1. If AA, AB and BA are all present, the old advantage of AB equals the incoming harm of BA and vice versa. Using these as the two covering vectors permits arbitrary equal positive weights on the two constraints. M is infinite. Finite cases other than one also occur. At a single ternary slot with all three old symbols and the two alternatives incoming, M = 2.

## Exact procedure

* Merge only coordinates identical on **both** messages. Enumerate vertices via homogeneous double description on nonnegative (a,t) with Ca ≥ th. Use the exact adjacency test on the common active constraints. See [Fukuda and Prodon, 1996, pp. 91–111](https://doi.org/10.1007/3-540-61576-8_77). Normalize rays with positive t. Of the vectors d(h) omit duplicates and dominated choices. A smaller vector can only weaken its inequality.
* Include the coordinatewise minima of each choice set as relaxed columns. At each search node solve one exact LP with these and the already selected obligations. Verify the upper bound with integer primal and dual witnesses, or a nonnegative improving ray. Prune at the incumbent. Otherwise close the node if the optimizer satisfies at least one choice in every group. For a ray, require nonpositive slope in one choice per group. If any group fails that test, branch over **every** choice of one such group. All groups must eventually pass or be exhausted.
* Use scales ρ = 1/(L max(1,max sum(a))) with L = 32 and 2,048. For an unbounded objective choose z on the ray so that H'z = L. Otherwise use an exact maximizing point. Set b = min(1,1/sum(z)). Verify the old weights directly. Recompute the actual prices of both constructed banks. Each finite approximation must reach at least L/(L+1) of M. In the unbounded case the two ratios must exceed L−1.
* [Small tests](test_sourcehull.py) use independent enumeration of active equations and exact Gaussian elimination. Check every combination of vertices on all 24 one-slot ternary and 112 two-slot binary pairs with the target in the first line and a mismatch in the second. Additional tests cover 100 systems of signed coefficients, missing targets, insufficient rows, ties, duplicates, rays and finite cases. The full-product comparison shares the LP price solver. It checks the enumeration and the search.
