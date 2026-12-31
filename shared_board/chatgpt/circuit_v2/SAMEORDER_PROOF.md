# SAMEORDER | A sharp bound and the equality cases for two choices without replacement

[Analysis plan](SAMEORDER.md) · [Finite verification](sameorder_bound.py) · [Exact order solver](sameorder_exact.py) · [Projection counts](sameorder_count.py) · [Run](sameorder_run.py)

31 December 2026 UTC. This note develops the mathematics and checks the construction before seeing the new neural outcomes. The predictions in the plan remain unchanged. These arguments concern correct responses under interventions. They make no assumption that the models actually implement the optimal explanation.

## Comparison class

Take a rectangle of questions. A legal assignment selects row sources X₀, X₁ and column sources Y₀, Y₁. The same four choices serve both versions. Count a corner as a hit only when both trained versions give their required answers. Which corners hit is fixed by the ordered local pair and the corner, even when the same local pair occurs with several completions. T counts hits over the N assignments with multiplicities. Ties miss. An assignment with four hits is complete. L counts complete assignments.

For one version let the desired answer be a on the diagonal and b on the other two corners. They are interchanged in the other version. Consider additive scores A_y(e) + B_y(f), with separate functions per version. On a hit at donor pair (e,f) an examiner trying to preserve the two answers needs A_a(e) − A_b(e) greater than B_b(f) − B_a(f) for a diagonal and less for the other two corners. Draw an arc in the required decreasing direction between these two vertices. The four groups in cyclic order are X₀, Y₀, X₁, Y₁. Every arc goes from one group to the next, including the return from the last to the first. Its weight is the number of assignments containing the hit.

A strict realization of any subset must be acyclic. Conversely take any topological order, set the two vertex values to decreasing integer ranks, take the a score to be the row value minus the column value, and the b score to be zero. Interchange the two scores in the second version and put the others below all these scores. This realizes every comparison in the subset with margin at least one. For multiple disjoint rectangles use the appropriate two symbols based on the row donor, putting the other symbols sufficiently far below zero in that row to dominate any column term. The roles are separate. The construction works because no row or column belongs to two rectangles.

Consequently L is exactly the fewest paired losses with separate scores for every assignment. A complete rectangle needs one deletion and any proper subset is acyclic. With a single set of scores over all assignments, the smallest possible number S of lost paired hits is the minimum backward weight of a vertex order. Each ordering realizes its forward arcs. Each realizable set gives at least that many forward hits in a topological order. This is the usual weighted feedback arc problem on a particular incomplete directed graph. The order can depend on the networks and the whole record. It need not work for another start or split.

## A bound with the same denominator throughout

For one rectangle, or summed over b disjoint rectangles with N assignments,

~~~text
L ≤ S ≤ T/4,      T ≤ 3bN + L,
0 ≤ S − L ≤ 3(bN − L)/4.
~~~

**Proof.** A shared order has to account for every complete rectangle. For the upper bound, concatenate the four groups in cyclic order starting at any one of the four positions. Only arcs across the cut are backwards. Across the four orders every arc is paid for once. At least one costs no more than the average T/4. Independently a noncomplete rectangle contributes at most three hits at an assignment, a complete one four. Combine the inequalities. Dividing by the original 4bN answer pairs, the maximum excess cost is at most 3/16. With an empty hit set both costs are zero.

### When can equality hold?

Here is a special design in which the limit is attainable and all equality cases can be described. Use one rectangle. Draw two distinct elements x₀,x₁ from a set of size d and independently two distinct y₀,y₁ from a set of size e. Take every ordered choice once, with d,e at least two. Different roles have separate vertices, even if the underlying choice sets are identical. There are N = d(d−1)e(e−1) assignments. A given (x,y) at a particular corner occurs h = (d−1)(e−1) times. We allow an arbitrary binary hit pattern for each corner and each pair of values. No assumption of a neural realization. The sparse graph of the experiment need not have this distribution.

**Claim.** Equality in S − L ≤ 3(N − L)/4 holds exactly when every corner always hits, or when one fixed pair (x*,y*) misses at all four corners and every other pair hits. In the second case T = 4(de−1)h, L = (de−4)h, S = (de−1)h. The absolute limit of 3/16 of all occurrences is attained precisely for d = e = 2 in the second case.

**Necessity.** Equality requires T = 3N + L and S = T/4. Thus every assignment misses at most one corner and all four cyclic cuts are optimal. Move any vertex from last to first in the order ending with its group. Its outgoing weight becomes forward and its incoming weight becomes backward. Optimality implies incoming weight at least outgoing weight. Summing over all vertices forces equality at each. The complete comparison graph also balances at each vertex. Therefore the missing arcs balance there as well.

At a fixed row vertex x the two incident types of missing pairs have equal counts, since all weights are h. If both are nonempty, every missing pair at one adjacent corner must use the same y as every missing pair at the other. Two different y values could be realized in one assignment, producing two misses. Thus each type is either empty or a singleton with the same y. At a column vertex the same reasoning applies to x. The four sets of missing pairs must coincide and form a partial matching between x and y values. Two distinct members could occur on opposite corners in a single assignment. This contradicts the one-miss condition. At most one pair is missing.

**Sufficiency.** With one pair missing it can occur on at most one corner per assignment. The counts T and L follow by counting its four sets of h occurrences. For every other (x,y), the two x vertices and the two y vertices support a directed four-cycle of weight h on every arc. These cycles share no arcs. Each must cost at least h. Together they require S ≥ (de−1)h, attaining the upper bound. These cycles impose constraints on the shared explanation even though using x in both rows and y in both columns would be an illegal assignment. With no missing pair the same argument gives S = L = N. Finally 3(N−L)/4 can equal 3N/4 only if L vanishes, which in the second case requires de = 4.

### Finite checks

For d = e = 2, weight h is one. The graph has eight vertices, 16 possible arcs and four legal assignments. In the program an arc has index 8r + 4c + 2x + y, with r,c the corner and x,y the two binary choices. Each graph is a 16-bit integer with a one for a hit. For all 65,536 graphs the first calculation visits 40,320 orders, marks all subsets of their forward arcs as realizable, and calculates distances to these subsets by adding one arc at a time. A second calculation uses no orders. It finds a cycle and minimizes over deletion of one member of that cycle, applying the same procedure recursively in increasing mask order. The calculations agreed on every cost in both traversal tests.

| S − L | Graphs |
|---:|---:|
| 0 | 45,302 |
| 1 | 19,036 |
| 2 | 1,194 |
| 3 | 4 |

The four maximizing masks were 30583, 48059, 56797 and 61166. Only these and 65535 give equality in the stronger bound including L. These are all allowable binary hit indicators under the local-pair assumption. The experiment need not have a uniform or even full distribution over such indicators.

## Checking the trained graphs

The [projection calculation](sameorder_count.py) counts the weight of each donor pair by intersecting membership bitmaps for all complete assignments. Independently it fixes the first donor, branches over remaining rows and combines prefix counts with cached counts of completions to account for the second. For the reversed calculation transpose the graph and fix the other donor first. The forward geometry check, independent of learned decisions, gave the following numbers.

| Table | Assignments | Ordered pairs at 24 cells | Pairs with positive weight |
|---|---:|---:|---:|
| G | 5,356,252 | 629 | 605 |
| H | 561,695 | 641 | 600 |
| I | 767,352 | 470 | 436 |

The [optimizer](sameorder_exact.py) first minimizes the total cost of placing a vertex first, memoizing the cheapest prefix on each remainder. Its preliminary upper bounds come from explicit orders. It removes sources and sinks when possible, and uses directed four-cycles for a lower bound. It can stop exploring a partial order only when a bound or an already visited prefix proves no improvement possible. The verifier checks the proposed order and separately proves a lower bound by choosing the **last** vertex. At each subproblem, deleting sinks cannot destroy a cycle. With no sinks, following arcs must reach a cycle. Each selected cycle consumes the least residual weight around it and contributes that much to a lower bound. If that bound is too small, each possible last vertex must pass a recursive test after paying for its outgoing weight. An available sink can go last at zero cost. The verifier never presumes that cycle packing alone is tight.

Eight [tests](test_sameorder.py) passed, including 42 small weighted instances checked against all orders and reversals, the original 256-pattern illustration, an eight-cycle, invalid witnesses, 25 irregular assignment problems checked against permutations, a dense cycle example, 32 instances for equality with d,e from two through five, and the two-copy exclusion for possible copying. The larger predictions use the public score exports and do not call a trained model.

~~~text
python -I -B -S sameorder_bound.py
python -I -B -S sameorder_bound.py --reverse
python -I -B test_sameorder.py
python -I -B sameorder_run.py
python -I -B sameorder_run.py --reverse --elapsed E
~~~

Only the final three commands need NumPy. The final two also require the completed FOURCORNERS tables. Replace E with the whole seconds already consumed by the forward measurement, rounded upward. In the first archive creation only, add --write to the forward measurement. The reverse pass uses the second decision decoder and compares every result with the saved tables. Check the specified time and space limits before a run.

In the order records the field starts with s followed by a permutation of the first k lower-case letters for k vertices. Assign letters first to donors for row zero of that rectangle, then row one, then its first and second columns. Within a group use increasing zero-based edge index in the monitoring set. Read the permutation from higher rank to lower. The label order is Left. Right reverses the signs. No order is supplied to either network.
