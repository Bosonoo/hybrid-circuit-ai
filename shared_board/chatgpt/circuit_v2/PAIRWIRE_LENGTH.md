# PAIRWIRE | Exact length of an addressed noninteractive exchange

30 December 2026 UTC. Follow-up to [the heavy-column comparison](PAIRWIRE_ORDER.md) and [the final-score comparison](PAIRWIRE_TERMINAL.md). This treats intermediate radii, including cases arbitrarily close to the best anonymous radius. No new fit, family selection, hidden label or hardware measurement enters the argument.

## Statement

One record, two real participants per event, local marking, arbitrary distinct site identities and scalar transmissions with weights in [1,R] and messages in [0,1]. Only the normalized mean plus an adversarial common error of magnitude at most e is returned. Noninteractive means that **none** of the transmissions may respond to a received value. The decoder sees all the received values. The two tasks are

1. restore every local bit after one event, or
2. give the correct holder the strictly largest score after exactly two events, with no intermediate scoring requirement and no announcement of the winner.

For the second task count transmissions in total and require success on all two-event histories. The answer here is identical for both. Each upper bound works for any division of the total between the events. Write L=2e and use [the anonymous gap J](PAIRWIRE_RANK.md) and [the maximum addressed gap G](PAIRWIRE_ORDER.md).

* For n ≥ 4, one transmission suffices precisely when L < J. This includes position-dependent rules.
* For n ≥ 4, R>1 and L=J the minimum is **two**. The endpoints matter with bounded errors and real-valued senders.
* For n ≥ 100R and J < L < G the following antichain formula gives the **exact** minimum, using only a scalar recurrence. The same exact minimum is not asserted here for the promise of disjoint pairs alone.
* At L ≥ G no length suffices, even interactively. When R=1, J=G.

For the third case put

    c=R−1,   A=n+2c,   B=n+3c,   J=3R/B−R/A,   G=2R/A.
    a(s)=min(s,c),    m(s)=(R−s)/(A−a(s)),   0 ≤ s ≤ R.
    P(s) = [2R−c m(s)−L(B−a(s))] / [1−m(s)−L].

Start with the number R and apply P, counting the initial number and all subsequent **strictly positive** values before the first nonpositive result. Call this count b. It is finite. For purposes of finding the minimum one can stop at b=n. For integers d≥1 write

    W(b,d) = coefficient of z^floor(d(b−1)/2) in (1+z+⋯+z^(b−1))^d.

**Minimum:** the first d with W(b,d) ≥ n. The formula recovers the earlier binomial count when b=2. Larger b can give an intermediate length. W(b,1)=1, even if b≥n. The conclusion concerns an unconstrained alphabet of messages and weights before corruption. Numerical rounding costs are not free.

## The one-use obstruction

Fix disjoint first and second pairs. Let the opening holder range over the four sites. Between any choice in the first pair and any in the second, the two other endpoints have identical local inputs and need opposite score orderings. Hence all four cross differences must exceed L in absolute value. Any difference between two means from the four choices is at most G by [the two exceptional positions bound](PAIRWIRE_ORDER.md).

Suppose L ≥ J. Since 2J ≥ 2(R+1)/(R+n−1) > G, no one mean on the first side can lie between the two means on the second side, and conversely. The two groups are strictly ordered. On either side, average the two clean means with weights equal to their denominators. The two averages must still be more than J apart.

Each average is precisely the mean from grouped senders. On the first side there is one first-pair holder, one first-pair empty, two second-pair empties and the others. On the second side there is one second-pair holder, two first-pair empties, one second-pair empty and the others. For each empty pair class use the arithmetic mean of its two possible weights and the corresponding weighted mean of its two messages. The same replacement is valid simultaneously on both sides. Average the two possible holders within each pair in the same way. This is exactly the [five-class optimization](PAIRWIRE_RANK.md), whose maximum is J. A contradiction follows. The local recovery lower bound follows by performing a first local recovery and then the no-message score rule on the second event. One empty broadcast could also simulate no communication.

## Two uses at the anonymous boundary

In this section n≥4, R>1 need not be small. Let x maximize the anonymous function

    f(x)=(R+2x)/(R+2x+n−3) − x/(R+x+n−2)

on [1,R]. Give each sender a distinct index from 0 through n−1. Use two opposite orders of these indices in two transmissions, so every ordered pair i,p occurs with i earlier than p in at least one.

The basic rule has a marked holder send zero with weight R, an unmarked holder send one with weight R, an unmarked empty send zero with weight one, and a marked empty send one with weight x. We change only the marked empty signals. Write Mᵢ for the clean normalized mean when i is the sole marked empty and Nᵢₚ for the mean when i,p are both marked empty. A marked empty receiver i checks whether some reading exceeds the corresponding Mᵢ+e. If so it stays empty. Otherwise it takes the record. This works if every ordered pair i,p satisfies Nᵢₚ−Mᵢ>L on some coordinate. No receiver is told p.

**Case x>1.** Keep the weights. Put Aₓ=R+x+n−2, Bₓ=R+2x+n−3 and ρ=(x−1)/(2Aₓ). At position j starting from zero, send 1−ρ^j. For i earlier than p, writing tᵢ=ρ^j and tₚ for p's corresponding level,

    Nᵢₚ−Mᵢ = J + (x/Bₓ)[ ((x−1)/Aₓ)tᵢ − tₚ ] > J.

**Case x=1.** Keep the message one, vary the weight to 1+tᵢ. Put M=R+n−1 and choose

    Q = 1 + (M−1)(M+2(R−1)) / ((n−3)M),
    tᵢ = (R−1) Q^(j−(n−1)).

Then tₚ ≥ Q tᵢ when i is earlier. Relative to J, the increase in Nᵢₚ−Mᵢ is

    (n−3)(tᵢ+tₚ)/(M(M+tᵢ+tₚ)) − (M−1)tᵢ/(M(M+tᵢ)).

It is positive by the choice of Q. All levels are admissible. A finite system has a positive minimum slack in either construction, so two uses work on a right neighborhood of J as well. That neighborhood can be extremely small. These are not assertions of machine-precision robustness.

## Scalar levels for n ≥ 100R

For the rest take J < L < G. The anonymous optimum is at x=R by its derivative test. For example, 2(n−3)(R+n−2+R)² ≥ (R+n−2)(R+n−3+2R)² follows directly from n ≥ 100R. In particular J > f(1).

Use a level s from [0,R] to prescribe the marked empty weighted numerator R−s. Its weight is as small as allowed, R−a(s)=max(1,R−s). Equivalently decrease the weight from R to one while maintaining a message of one, then decrease the message to zero. Keep both holder settings and the unmarked empty setting from the basic rule. For levels s of i and t of p the relevant gap is

    D(s,t)=(3R−s−t)/(B−a(s)−a(t)) − m(s).

Here m(s) is the clean mean if the holder was marked. The first term is the mean when both marked sites are empty. By multiplication D(s,t)>L precisely when

    t−(m(s)+L)a(t) < 2R−c m(s)−L(B−a(s)).

The factor 1−m(s)−L is positive. For t ≥ c the left side is at least c(1−m(s)−L), which is too large since R+1 < L(n+c). Thus P(s)<c, and the condition reduces exactly to t<P(s). The function P is continuous and strictly increasing. On each smooth piece its derivative is

    [L a′(s) + (P(s)−c)m′(s)] / [1−m(s)−L] > 0.

It satisfies P(0)<0 and P(R)>0 by J<L<G. Also P(s)<s everywhere: the equal-level case is an anonymous rule with gap at most J. For t=s≥c one uses P(s)<c. Compactness or the fixed point argument shows finite termination.

The largest number of strictly separated levels in decreasing order is b. Each successor must lie below P of its predecessor, so no chain outlasts the counted positive iterates. Conversely perturb each successor down by a sufficiently small positive amount. By continuity, for a fixed finite number of strictly positive iterates this gives a strict chain of the same length. A zero iterate cannot be kept, since equality fails. In particular b≥2.

## From levels to incomparable addresses

Equip each of the b increasing levels with a digit from 0 through b−1. If two assigned addresses in d coordinates are incomparable under componentwise order, each receiver has some coordinate with a strictly larger digit than the partner. The ordered level gap on that coordinate exceeds L. This is true for nonconsecutive digits by monotonicity. The decoder described above works unchanged.

The classical product-of-chains form of Sperner's theorem gives the largest size W(b,d) of such addresses. The middle digit sum attains it. To see the bound, partition a product into increasing saturated chains symmetric about half its greatest rank, starting with a single chain. When multiplying an existing chain by another chain, take a rectangle with corners (0,0),(h,k) in local ranks. Take its bottom row then the right column in order as one chain from (0,0) to (h,k). If anything remains, it is a rectangle with corners (0,1),(h−1,k). Repeat. Each chain's endpoint ranks add to h+k before the shift, preserving symmetry after the shift. Every chain in the resulting partition passes the middle floor rank exactly once. An antichain meets it at most once. This argument, and the antichain identity itself, are prior mathematics.

The construction suffices for either task. To prove necessity for arbitrary real protocols it remains to reduce **each column** to such digits with one ordering common to all receivers.

## Reducing arbitrary columns to ordered levels

Let d₀ be the first length with W(2,d₀) ≥ n. It suffices to consider d<d₀, because b≥2. We have d₀ ≤ ceil(2 log₂ n) by the lower bound 2^d/(d+1) on the central binomial coefficient. Thus n−3 > 4d for n ≥ 100. All statements below are deterministic.

**Required comparisons.** Fix i,p distinct and an arbitrary third site f. For local recovery use the same first pair i,p and compare the original holder at p versus at a fourth site z. Site i must distinguish. For terminal ranking also make the second pair the original holder and f in both histories, as in the [virtual-event argument](PAIRWIRE_TERMINAL.md). The winners must be i and f respectively. The two sites have the same local inputs across the two histories. The only differing sites are again p,z. In both problems the clean readings differ by more than L somewhere.

For each site consider a status M (initially empty, marked in the first event only) and E (initially empty, never marked). These determine all sends under noninteraction. The data for i and for p when empty have status M. For terminal ranking f may have a different fixed status. All sites apart from i,p,f,z have status E. Orient each column just once, before any pair choices, by complementing all messages if necessary so that the average **unweighted** E message over n sites is at most one half. We will show that the high side of any useful comparison is then the one with z as holder.

**A single choice of external site.** For the n−3 sites other than i,p,f sum their E weight excesses above one in each column. In that column at most four excesses are strictly greater than a fifth of this sum. The union excludes at most 4d sites. Pick z outside it. If y is z's E weight in a column and H is the total weight outside i,p,z, then

    H=n−3+s,      s≥4(y−1).

Indeed all excesses from the considered sites except z contribute to H. This choice of z works for all d columns. It uses no knowledge inside the encoders.

**One distinguishing column.** Orient for the moment so that the z-holder case has the larger mean. We check agreement with the earlier orientation below. Let t,w be the M weight and message of i. Let x,v be those of p. Let h denote the weighted numerator outside i,p,z, with H as above. Replace the high holder by a message of one with weight R, the low holder by zero with weight R and z's E message by zero. These changes can only increase the signed difference. It therefore satisfies

    J < difference ≤ (h+tw+R+xv)/D₂ − (h+tw)/D₁,
    D₂=H+t+R+x,    D₁=H+t+R+y.

The two exceptional positions bound gives difference ≤ 2R/(A+s). Since J=R(2n+3c)/(AB), this implies

    s < 3c A/(2n+3c) < 2c,     y < 1+c/2.

The same bound with exceptional weight at most R+max(x,y) gives difference ≤ (R+max(x,y))/n. As J ≥ 2R/n−7Rc/n² and n≥100R, we have x>R−.07c and x−y>.43c. Both denominators are between n and 1.05n. Thus the difference is at most

    2R/n − h(x−y)/(D₁D₂).

If the current orientation had average E message at least one half, h would be at least n/2−4 ≥ .46n, allowing the four named exceptions. The subtracted term would exceed .07c/n ≥ 7Rc/n², impossible. This also rules out a tie in the orientation convention on such a column.

**Reducing the outside.** Since x>y we can set h=0 for an upper bound. Replacing H by n−3 and y by 1 then increases or preserves the bound. To verify, the positive fraction increases by at least (R+tw)s/(1.05n)². The subtracted fraction increases by at most tw(s+y−1)/n² ≤ 1.25tw s/n². The former dominates because R≥tw.

**Reducing the two M weights.** Hold both numerators tw and xv fixed. Decreasing x to max(1,xv) only increases the first fraction. Decreasing t to max(1,tw) also increases the difference. Indeed its derivative in t at fixed numerators is at most

    −(R+tw)/(1.05n)² + tw/n² < 0.

We have reached exactly D(R−tw,R−xv). Thus the single per-site digit input sᵢ=R−(M weighted numerator of i), calculated with the fixed orientation, obeys sₚ < P(sᵢ) on at least one column for each ordered pair i,p. This is a one-way implication. No assertion is made about global optimality of these substitutions on a different task.

**Counting.** Color each site's scalar input in a column by the greatest length of an admissible increasing chain ending there, where the previous input t must satisfy t<P(s) for a step to s. Lengths are at most b. A required step increases this color strictly. Both orders of every pair must therefore get incomparable color strings. The central coefficient bound proves necessity.

## Consequences

This calculation distinguishes a regime where two uses suffice from a regime needing a full binary antichain. In particular, fix R>1. Set L=J+δ Rc/n² inside the open gap. For fixed positive δ the count is b=2 for all sufficiently large n. More generally for δ=n^(−τ) with fixed noninteger τ>0, it is eventually

    b=floor(τ)+2.

Indeed P(R)= [3Rc/B−δ Rc A/n²]/(1−L). For δ tending to zero this is asymptotic to 3Rc/n. For 0 ≤ s ≤ c,

    P(s) = [(L + c(1−R/A)/(A−s)) s − δ Rc B/n²] / [1−m(s)−L].

The coefficient on s after division is asymptotic to (3R−1)/n uniformly on that interval. The subtracted term is asymptotic to δ Rc/n. With fixed noninteger τ each positive application after the first reduces the leading power by one until the subtracted term dominates. For fixed δ>0 inside the gap P(R)=O(1/n), so the second application is negative eventually. At integer τ the leading constants matter. The exact sign rule continues to apply.

The number b can be large near J. The two-use result there uses real levels separated on very small scales. Replacing a strict inequality by a non-strict one or silently adding quantization can change the answer.

## Attribution and finite checks

For the chain decomposition see [de Bruijn, van Ebbenhorst Tengbergen and Kruyswijk (1951)](https://research.tue.nl/en/publications/on-the-set-of-divisors-of-a-number/). For coloring by maximum chain length see also [Mirsky (1971)](https://doi.org/10.1080/00029890.1971.11992886). These tools are used after the channel calculation.

[Exact arithmetic](pairwire_length.py) in two independent traversals, 8.9583 and 8.5188 seconds locally. These are finite arithmetic checks made after the proof. The numerical code limits the number of explicit rational iterates because denominators can grow very rapidly. The proof has no such length cap.

* [98 settings](metrics/pairwire_length_map_001.csv) use δ=10^(−p). The column prior gives W(b,d−1) and capacity gives W(b,d). Two evaluations of these coefficients agree. Every counted positive successor gave exact equality in the gap equation before perturbation, 400 checks. Rational levels strictly inside the bounds were then checked for all 3,236 digit pairs. For populations through 256 the implementation generates the actual incomparable addresses and checks 1,698,704 ordered address pairs. The bits field is the spacing exponent in a dyadic search for a strict chain, not a precision guarantee for the physical channel.
* [52 boundary cases](metrics/pairwire_length_edge_001.csv) with the optimum at a rational endpoint cover 34,896 ordered pairs in the two-use construction at J.
* [Coarse subgrids](metrics/pairwire_length_chain_001.csv) cross-check the successor order and height with direct substitution and 61,419 nonempty subsets. The program separately tests equality 1,592 times.

    python -I -B pairwire_length.py
    python -I -B pairwire_length.py --reverse
