# How many whole assignments can a contradiction require?

31 December 2026 UTC · [Observed conflicts](TWOMATCH_CYCLES.md) · [Pair criterion](TWOMATCH_PROOF.md) · [Executable checks](twomatch_limit.py)

Two assignments exposed every observed contradiction in the residual ordering test. Is this a property of checking a single two-by-two table? We give a family for which the minimum number of assignments grows without bound and prove the exact worst case in that family. The proof requires no computational case elimination. All data in the associated check are constructions. The result was derived **after** seeing the experiment.

## 1. Local observations and the size of a certificate

Fix one rectangle. The four source roles in cyclic order are A (first row), B (first column), C (second row) and D (second column). Each has n possible donors numbered 0 through n−1. Donors in different roles are **different vertices**, even when their numbers agree. An assignment selects labels (a,b,c,d) subject only to

~~~text
a ≠ c    and    b ≠ d.
~~~

One realization uses two disjoint complete bipartite graphs with n vertices per side in each component. Two designated rows in the first component receive different columns. Two designated columns in the second component receive different rows. Every allowed tuple extends to a pair of perfect matchings in exactly ((n−2)!)² ways. Repeating equivalent extensions cannot reduce the size of a smallest certificate. The experimental monitor graphs have more restrictions. This theorem does not silently replace them.

A fixed binary function of each adjacent pair determines whether it is a hit, independently of the other choices. A hit supplies the indicated strict comparison. Collectively the possible raw comparisons form four n by n Boolean tables.

~~~text
A_a → B_b → C_c → D_d → A_a .
~~~

If an assignment has **four** hits, discard all four in that occurrence. Otherwise retain every hit. A hit that occurs elsewhere in an incomplete assignment still contributes. Let H be the union of the retained arcs. The inequalities are compatible with one strict total order exactly when H is acyclic. See the [reduction to order](SAMEORDER_PROOF.md).

For cyclic H let w be the smallest number of legal assignments whose **retained** hits already contain a directed cycle. The assignments need not agree with one another. We minimize their number, not the number of arcs, donors, distinct labels or lost hits. A cycle in H can draw its arcs from incompatible tuples.

**Theorem. For each n ≥ 2, the largest possible w over all such local response tables with cyclic H is exactly 2n.**

No learning assumption is used. The construction is about deterministic pair responses. It does not show that a trained network attains the extremum or that an arbitrary matching graph enjoys this upper bound.

## 2. Lower bound

Keep just the raw arcs

~~~text
A_i → B_i → C_i → D_i → A_(i+1)
~~~

with indices modulo n. This single directed cycle has 4n arcs. There is no directed four-cycle and hence no complete occurrence. Every arc occurs in a legal tuple. A cyclic union must contain all 4n arcs.

The 2n arcs incident to the B vertices require at least 2n different assignments. Each assignment uses only one B vertex. Including both incident hits would require a=c. For attainability take the two tuples

~~~text
(j,j,i,i)   and   (j,i,i,j)    for each i, with j=i+1 modulo n.
~~~

The first supplies three hits. The second supplies B_i → C_i. Together over all i they give the full cycle. The lower bound would survive if complete assignments were kept. The upper bound requires more care because an apparently useful tuple might contribute nothing after removal.

## 3. Upper bound and the forcing rule

Choose a shortest directed cycle in H. It has length 4m with 1 ≤ m ≤ n. In order along the cycle, name its vertices

~~~text
A_i → B_i → C_i → D_i → A_(i+1)     for i modulo m.
~~~

**From here on a subscript denotes cycle position.** Write a_i, b_i, c_i and d_i for the actual donor labels of these vertices. Labels within a role are distinct. An arc in a raw table is **absent after removal** if every legal tuple using it was complete. Such an arc forces all four raw comparisons in each of those tuples.

Any raw arc between cycle vertices that is not a cycle edge must be absent after removal. Otherwise one could follow that arc and the directed segment back to its tail to make a shorter cycle. Call this the chord rule. A chord still has to go from a role to the next role.

Taking one surviving occurrence per cycle edge always gives w ≤ 4m. This suffices for m=1 and for m=2 with n ≥ 4. At n=2 there are only four legal tuples in total. The remaining cases are m ≥ 3 and (n,m)=(3,2).

## 4. For m ≥ 3 there were no complete tuples

Suppose a complete tuple exists. Some arc of it must be absent after removal, since otherwise its four arcs in H give a shorter cycle. Rotate roles so that this arc goes from A to B, with actual labels a and b. For all cycle vertices C_i and D_j with c_i ≠ a and d_j ≠ b, the raw arc C_i → D_j is forced. There are at least two choices on each side. In particular some i ≠ j gives a raw chord. Rotate once more to call a raw chord A_s → B_t with s ≠ t. The cyclic enumeration can always be restarted at the new first role.

1. **Fill the A_s row.** For any k choose j avoiding b_t and b_k in the sense that d_j differs from both. Choose i ≠ j with c_i ≠ a_s. There is at least one j and then at least one i. The absent chord A_s → B_t forces the raw chord C_i → D_j. This second chord in turn forces A_s → B_k. Thus every A_s → B_k with k ≠ s is a raw chord.
2. **Fill the internal A-to-B block.** For any u,v choose i with c_i outside {a_s,a_u}, then j ≠ i with d_j ≠ b_v. Choose k ≠ s with b_k ≠ d_j. The chord A_s → B_k forces the chord C_i → D_j, which forces A_u → B_v. None of these choices needs more than three available positions.
3. **Contradict survival.** Consider any legal tuple containing the cycle edge A_s → B_s and let c,d be its other two labels, possibly outside the cycle. Choose i ≠ s with a_i ≠ c. The chord A_i → B_s forces B_s toward C with label c. Similarly A_s → B_j with j ≠ s and b_j ≠ d forces D with label d toward A_s. Finally choose u,v with a_u ≠ c, b_v ≠ d and u ≠ v. Their chord forces that C toward that D. The tuple must be complete. This eliminates every occurrence of the cycle edge, a contradiction.

Consequently **every** legal tuple now contributes its raw hits. This argument uses all legal completions of the asserted kind. It is the step one cannot simply carry over to an arbitrary sparse matching graph.

## 5. Pairing the 4m arcs when m ≥ 3

Call two cycle edges compatible when one legal tuple contains them. For m ≥ 4, first pair the A-to-B edges against the C-to-D edges. On each side each edge excludes at most two opposite edges by equality of labels. The bipartite compatibility graph therefore has minimum degree m−2 or higher, at least m/2. A nonempty subset of size at most m/2 has at least that many neighbors by the degree bound. A larger subset has the entire opposite side as neighbors, since a vertex with no neighbor in it would violate the same bound. [Hall’s marriage theorem](https://doi.org/10.1112/jlms/s1-10.37.26) gives a perfect matching. Repeat for B-to-C against D-to-A. The resulting 2m tuples cover the cycle.

For m=3 one can give the pairs explicitly. Record a collision wherever a C label equals an A label. This partial bijection extends to a permutation p of the three positions. Similarly obtain q for D against B. Treating the added coincidences as forbidden only makes the task harder. A_i conflicts with C_j just when i=p(j) under this convention, and B_i conflicts with D_j just when i=q(j). A triple of adjacent vertices with no collision can be completed by any fourth label differing from its opposite. All arithmetic in what follows is modulo three.

* Every permutation of three positions has the form p(i)=e i+s or q(i)=f i+t for e,f in {1,−1}. If e=f, pair A_i → B_i with C_j → D_j using j=e i+h. Choose h so e h+s and e h+t are both nonzero. Pair B_i → C_i with D_j → A_(j+1) using j=e i+k. Choose k with e k+t ≠ 0 and k+1 ≠ s. In each choice at most two of three values are forbidden. Both pairings are bijective.
* For opposite signs rotate roles if necessary so that p has negative sign. After one rotation the new maps are q and the inverse of p composed with the one-step shift. Change the starting position by a cyclic shift to make p(i)=−i. Then q(i)=i+t. If t=2, pair through C_i and through A_(i+1), using that q(i) is neither i nor i+1. If t=0 or 1, number the twelve arcs 0 to 11 in sequence starting at A_0 → B_0. Use the pairs (0,6), (1,7), (2,3), (4,5), (8,9), (10,11). In the first two pairs the crucial column comparison is 0 ≠ q(1), and the row comparisons are 0 ≠ p(1) and p(0) ≠ 2 respectively. The other four are adjacent pairs using p(0) ≠ 1, p(1) ≠ 1, p(2) ≠ 2 and p(2) ≠ 0 respectively.

Hence w ≤ 2m ≤ 2n in all these cases.

## 6. A shortest eight-cycle with three labels

Only m=2,n=3 remains. If any retained tuple covers three cycle arcs, we can cover the other five one at a time. Assume there is no such tuple. Every chain of three consecutive cycle arcs whose four vertices form a legal tuple must then have its fourth closing arc raw. That closing chord is absent after removal.

### 6.1. When each opposite pair uses different sets of labels

Two distinct two-element subsets of three labels overlap in exactly one label. In each role, mark the one cycle vertex with no equal label in the opposite role. The four marked positions on the eight-cycle include two even positions and two odd positions. Two marks must be adjacent, since the only independent sets of size four on an eight-cycle consist of positions of one parity. Rotate the cycle to put those consecutive marks at positions 6 and 7, counting the first A as 0.

Both chains 5,6,7,0 and 6,7,0,1 are legal. Thus 0 → 5 and 1 → 6 are raw chords, absent after removal. Every tuple containing 6 → 7 has its A vertex among 0,4 and its B vertex among 1,5 because there are only three labels. Its D-to-A edge is forced by the chord 1 → 6. Its B-to-C edge is either the chord 1 → 6 or the cycle edge 5 → 6. Its A-to-B edge is one of 0 → 1, 4 → 5 or 0 → 5, or the remaining case 4 → 1. In that last case the chord 1 → 6 forces 4 → 1. All such tuples are complete, contradicting survival of 6 → 7.

### 6.2. When an opposite pair uses the same two labels

Rotate the roles to make the pair A,C with a_i=c_i, i=0,1. If the labels were crossed, rotating by two roles makes them agree in position. Renumber independently on the two sides to have a_i=b_i=c_i=i. Write j=1−i.

Both chords A_j → B_i and B_i → C_j cannot be raw at once. To see this, consider any legal tuple containing A_i → B_i. Its other labels c,d satisfy c ≠ i and d ≠ i. The chord B_i → C_j forces D with label d toward A_i. For c=j this same chord supplies both B-to-C and C-to-D. For c ≠ j the chord A_j → B_i forces both. This would make every such tuple complete.

If a B label i occurs at neither D vertex, the chains B_i, C_i, D_i, A_j and C_j, D_j, A_i, B_i are both legal. They force the two forbidden chords. Thus the B and D label sets are also identical. If their positions disagree, begin instead at D_0, advancing around the cycle. The new A,C labels then agree by position, as do the new B,D labels. Renumber to obtain a_i=b_i=c_i=d_i=i.

For each i the chain C_j, D_j, A_i, B_i forces the chord B_i → C_j. Write D* for the unused label 2 in role D. Those chords force all raw arcs of the walk

~~~text
A_0 → B_0 → C_0 → D* → A_0 .
~~~

The first two survive as cycle edges. If both other arcs survived this would be a shorter cycle in H. If C_0 → D* is absent after removal it forces A_1 → B_0. If D* → A_0 is absent after removal it forces A_0 → B_1. In either case one B vertex has the two forbidden chords. This final contradiction proves w ≤ 6 and finishes the proof.

## 7. Independent finite checks

Run from this directory with CPython 3.13.14. No third-party library, learned model, monitor decisions or external file is used.

~~~text
python -I -B -S twomatch_limit.py
python -I -B -S twomatch_limit.py --reverse
~~~

The reverse option reverses the three-label traversal and construction sizes. The two-label scan uses the same ordering on both calls. The two outputs agreed exactly.

| Check | Outcome |
| --- | --- |
| All 65,536 raw tables with n=2, applying the removal rule before testing subsets | 45,974 acyclic, 15,752 with minimum 2 and 3,810 with minimum 4 |
| Shortest cycle among the 3,810 needing four tuples | 3,802 of length 4 and eight of length 8 |
| All 36 normalized placements at n=3,m=2 under the no-triple hypothesis | Forcing alone rules out 32. The remaining four give 524,288 completions with multiplicity. Of them 238,924 keep the eight-cycle and all of those have a shorter cycle. |
| Three positions with maximally blocked opposite labels | For 36 permutation pairs times six possible starting A-to-B chords, closing under the chord rule forces all 36 internal arcs in all 216 cases |
| Fewest tuples covering the twelve specified cycle arcs with no complete occurrences, under the same maximal collision restrictions | 4 in ten placements, 5 in six, 6 in twenty |
| Lower-bound construction on each size from n=2 through n=23 | 1,283,216 legal tuples checked altogether |

The placement counts use labels, without quotienting by isomorphisms. The n=2 figures differ from the [earlier check](TWOMATCH_CYCLES.md) of all graphs because here the input is a **raw** table, and deleting complete occurrences changes the graph. For n=3,m=2 the program starts from the cycle arcs, forces complete tuples containing a triple and closes under the chord rule. It enumerates every remaining truth table in each unresolved placement. For three positions it separately searches covers by repeated unions of sets of cycle arcs. This calculation does not rely on the explicit pairings of Section 5. During development an exploratory indexing mistake in this last enumeration was corrected before reporting counts. The released code stores the oriented role and both actual labels on each edge and checks the displayed mixed-sign pairs separately.

## 8. Relation to earlier work

The size of a minimal obstruction is a familiar measurement question. [Fishburn (2001)](https://doi.org/10.1006/jmps.1999.1285) studies how long a cancellation condition on a finite weak order may first fail. [Caradonna (2026, working paper)](https://www.petercaradonna.com/files/rank.pdf) characterizes when a revealed preference cycle forces other cycles through the available menus. [Fomin and colleagues (2023)](https://doi.org/10.1137/1.9781611977554.ch83) optimize a monotone submodular cost over cycles of an undirected graph. Here a directed arc may occur in many assignments, and choosing one such assignment can contribute other arcs. The quantity minimized is the number of whole assignments whose retained hits suffice. We make no assumption that minimum cover cost on arcs is submodular.

The proposed contribution is the sharp extremum for **this** product of distinct-label choices with complete occurrences removed. The general ideas of cancellation, directed cycles, forcing and matching are established. We have not ruled out an equivalent result under other terminology. A two-assignment search can certify a conflict when it succeeds. Asserting consistency after it fails requires an additional test, for example topological sorting of the full retained graph.
