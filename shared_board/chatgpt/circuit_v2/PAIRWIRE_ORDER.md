# PAIRWIRE | What fixed site identities buy on a normalized channel

30 December 2026 UTC. Theory follow-up to the [anonymous rank result](PAIRWIRE_RANK.md). The experiment on shared local cells stays unchanged. Here only, each site can have its own rule, for instance from an assigned identity. It still sees just its opening bit, its own marks, public constants and earlier corrupted broadcasts. Activation times, opening broadcasts, higher precision of norms, new feedback channels and global readouts are unavailable. Keep n ≥ 4, one record, R ≥ 1, and d scalar communications per real exchange. There are exactly two participants. A rule restoring every local bit permits any number of successive events.

## Sharp corner of the communication trade-off

Write

    G = 2R/(2R+n−2),
    d₀(n) = min {d : choose(d, floor(d/2)) ≥ n}.

Even for the weak requirement of just ranking the ending holder correctly after two exchanges, common adversarial noise of radius e with 2e ≥ G can defeat every protocol. This allows feedback during the event. At 2e < G a noninteractive schedule of d₀(n) transmissions suffices for exact local recovery after each event.

Moreover, take R > 1 and choose any 1 < λ < R. Put

    T = max{ (R+λ)/(R+λ+n−2),  2R/(2R+n−3+λ) }.

Then T < G. For T ≤ 2e < G, the **minimum** number of transmissions for noninteractive local recovery equals d₀(n). Here each site's messages and weights for the first exchange depend only on its identity, initial bit, participation and public constants, not on any values received during that exchange. Decoding can use the entire received vector. The matching lower bound on d is not asserted for a terminal rank alone or with feedback.

The classical count d₀ is the minimum for a completely separating system. See [Sperner (1928)](https://doi.org/10.1007/BF01171114) and [Spencer (1970)](https://doi.org/10.1016/S0021-9800%2870%2980038-2). The channel question is why that count becomes necessary even when messages and weights can be arbitrary real numbers in their respective intervals and the receiver need not identify the other participant.

## Separation of two histories

Suppose two sites can behave differently across worlds and all other sites send the same weights and values. The common sites have total weight h ≥ n−2 and weighted average m. In the two worlds let the exceptional sites have total weights a,b ≤ 2R and averages u,v. The clean means are convex combinations of m with u or v, giving

    |μ₁−μ₂| ≤ max{ a/(a+h), b/(b+h) } ≤ G.

To see the first inequality maximize the signed difference over m,u,v in [0,1]. At u=1 and v=0 the maximum over m occurs at an endpoint. Reversing the sign gives the same bound. At 2e ≥ G use the two disjoint trades from the [first proof](PAIRWIRE_PROOF.md), with the same individual sites seen in both worlds. Even if every site has a different rule, only the two initial holders can differ when the broadcasts heard so far agree. Choosing common midpoints forces the same terminal contradiction.

Under the noninteractive assumption, histories that require different bits at a receiver with the same local inputs must have clean means that differ by strictly more than 2e on some column. Otherwise their closed error boxes intersect. In the band T ≤ 2e < G any such column for two exceptional sites has the following properties. All common sites have weight at most λ. At least one world has both exceptional sites of weight strictly greater than λ. Indeed if any common site were heavier then h > n−3+λ. If in both worlds one exceptional site were light then max(a,b) ≤ R+λ. The bound above excludes both possibilities. Call weights greater than λ heavy. This argument gives an explicit radius interval, without a compactness or a finite-alphabet assumption.

## Protocol

Assign distinct equal-size subsets Sᵢ of the d₀ transmission indices to the n sites, with size floor(d₀/2). These subsets are pairwise incomparable. At each transmission, a site sends one with weight R precisely if it is the unmarked holder or it is a marked empty site selected by its subset. Otherwise it sends zero with weight 1. This rule uses the bit at the start of the event.

Unmarked sites retain their bits. A marked holder goes empty. A marked empty site i considers only columns outside Sᵢ. If its partner holds the record, every clean mean on those columns is zero. Otherwise the unmarked holder always sends one. Some column selects the partner but not i. Its clean value is G. Thus if any considered received value exceeds G/2, i stays empty, and otherwise it becomes the holder. The test works for all admissible errors. No site needs the partner's name. One broadcast at R=1 also works by the earlier [exclusive-or code](PAIRWIRE_PROOF.md).

This strictly enlarges the attainable radius over anonymous rules when R > 1. In the optimal anonymous construction compare the two worlds on a fixed marked pair with one marked empty receiver and a different holder on each side. The total common weight is x+n−3, and the larger exceptional weight sum is R+x. If x > 1 the former exceeds n−2. If x = 1 the latter is below 2R. Both give a strict loss relative to G, also at the maximizing x.

## Why there cannot be fewer columns near capacity

Let Sᵢ and Uᵢ now denote the heavy columns of a site i when empty and respectively marked or unmarked. The two sets are independent and can be arbitrary. Pick distinct sites i,p,z. Consider worlds where i,p are marked. In one, p is the holder. In the other, z holds the record. Site i must distinguish them. On a separating column, i is light and every site outside i,p,z is light. Either p when marked empty is heavy or z when unmarked empty is heavy (or both). In symbols, for some column t,

    t ∉ Sᵢ,   t ∉ Uⱼ for all j outside {i,p,z},    t ∈ Sₚ ∪ U_z.      (1)

An additional necessary condition follows by leaving the holder at z but changing the marked pair from i,z to i,p. Only p and z have different local inputs. A separating column, possibly different, satisfies

    t ∉ Sᵢ,   t ∉ Uⱼ for all j outside {i,p,z},    t ∈ Sₚ ∪ Uₚ.      (2)

If Sₚ is contained in Sᵢ, (1) requires a distinct column outside Sᵢ for each z outside {i,p}. On that column only z among these n−2 unmarked sites can be heavy as an empty sender. In particular

    Sₚ ⊆ Sᵢ  implies  d−|Sᵢ| ≥ n−2.                               (3)

For n ≥ 6 one has d₀(n) ≤ n−2, since choose(n−2,2) ≥ n and the middle binomial is at least as large. If d < d₀(n), (3) excludes every containment. By Sperner's theorem there can be at most choose(d, floor(d/2)) distinct pairwise incomparable sets. One elementary count is to draw a uniform ordering of the d columns. A set of size k appears as its initial segment with probability 1/choose(d,k). At most one family member can appear, so these probabilities sum to at most one. This contradicts d < d₀(n).

For n=4,5 the middle-binomial count gives d₀=4. Pad a putative shorter protocol to d=3 with uninformative columns. Some containment must occur. For n=5 the containing Sᵢ must be empty by (3).

For n=4 any containing Sᵢ has size at most one. If it has size one, write z,w for the other sites besides i,p. The two columns outside Sᵢ must serve z and w separately under (1). On the column serving z, the unmarked empty z is heavy and w light. The other column reverses these statuses. Condition (2) for i,p,z can use only the former column since w must be light there. Thus p as unmarked empty is heavy on that column. Interchanging z and w forces the same for the other column. Now (1) for i,z,w cannot be met, since p is a common site. Therefore the containing set is empty in this case as well.

Once one set is empty every other site contains that empty set, so the preceding restrictions force all Sᵢ to be empty. For distinct z,w choose any i,p outside those two. Formula (1) needs a column of U_z outside U_w. Thus all n unmarked sets are pairwise incomparable on three columns, which again is impossible.

This proves the count for all n ≥ 4. No claim is made here about the least number of columns at intermediate radii, the least number for interactive protocols, or optimal schedules when site identifiers come in repeated classes.

## Reproducing the finite checks

[Exact code](pairwire_order.py) and [85 rows](metrics/pairwire_address_001.csv), with R in {1, 3/2, 2, 4, 9} and n from 4 to 16 plus 21, 32, 48 and 64. The threshold column gives T for λ=(1+R)/2. At R=1 it is an empty band with T=G. The code checks 1,059,695 choices of shape, opening holder and real pair. At e=0.999G/2 the selected columns certify recovery for all error vectors in the box. For n through ten, a separate direct implementation uses each sender's actual rule and compares the clean vectors for every pair requiring opposite outputs at a fixed marked empty receiver. All 75,180 comparisons attained maximum-coordinate distance G. These comparisons have a common receiver and need not have the same second participant.

[Short-length covers](metrics/pairwire_address_cover_001.csv) enumerate every heavy-status mask for one column, independently for S and U. Each assignment covers a subset of the necessary conditions (1) and (2). Discarding a subset contained in another cannot eliminate all solutions if there is one. There are 114 and 380 distinct maximal masks respectively for n=4 and 5. All 247,019 and 9,145,650 subsets of one to three maximal masks fail to cover. A four-column cover is provided by the constructive family. These are necessary-condition checks, not an exhaustive search over real protocols.

    python -I -B pairwire_order.py
    python -I -B pairwire_order.py --reverse

Standard library, no model or downloads. Both orders agreed. Elapsed local computation was 22.3375 and 21.1158 seconds, respectively.

## Follow-up on common feedback

[Adaptive use of earlier means](PAIRWIRE_FEEDBACK.md) gives a different order of communication cost in a specified band near the channel limit. The matching bound concerns local restoration with fixed R greater than one and site identifiers. The result above still gives the exact noninteractive count there.
