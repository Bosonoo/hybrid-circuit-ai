# PAIRWIRE | Sharp asymptotics at any fixed transmission budget

30 December 2026 UTC. This concerns a different limit from [the first feedback result](PAIRWIRE_PRECISION.md). Instead of fixing a fraction of the available gap we fix the number d of scalar transmissions. All logarithms are natural unless a base is indicated. Subscripts on constants refer to fixed parameters.

## The frontier

Fix R>1 and integer d≥2. Use n≥100R and the same c=R−1, A=n+2c, B=n+3c and clean thresholds J=3R/B−R/A, G=2R/A. For Z≥0 let

    L(Z)=J+exp(−Z) Rc/n².

Increasing Z decreases the error radius L/2 toward J/2. Let Z_fixed and Z_feedback be the infima of Z≥0 for which d scalar uses suffice in the two respective models. The interactive model may adapt to all earlier corrupted receipts. Then, as n grows with d and R fixed,

    Z_feedback ∼ ( n log n (log 2)^(d−2) )^(1/(d−1)),
    Z_fixed    ∼ ( n/κ_d )^(1/(d−1)) log n,

    κ_d = [Σ_{j=0}^{floor(d/2)} (−1)^j choose(d,j) (d/2−j)^(d−1)] / (d−1)!.

Both laws hold for local recovery on one exchange and for terminal ranking on two unrestricted exchanges. The infima avoid ambiguity about exact boundary attainment at finite n. A single opportunity to adapt suffices for the interactive equivalent. In particular at d=3 the adaptive logarithmic distance is asymptotic to √(n log n log 2) and the fixed one to √(4n/3) log n. These are logarithms of inverse margins above J in the stated units. They are neither absolute noise radii nor ratios of clock speeds.

At d=2 [the two-use theorem](PAIRWIRE_TAIL.md) gives equality of the actual admissible sets even at finite n. Here κ₂=1. At any fixed d≥3, the ratio Z_fixed/Z_feedback grows without bound even though both optimal noise levels approach the anonymous limit.

## Levels near the anonymous gap

For the iteration count b in [the exact length result](PAIRWIRE_LENGTH.md), take Z/log n tending to infinity. The estimates in [the first feedback note](PAIRWIRE_PRECISION.md) imply

    b ∼ Z / log n.

In detail set δ=exp(−Z). The first positive image of R is between Rc/n and 4Rc/n. Each later positive successor is at most (4R/n)s. When s≤δc/4 the next is nonpositive. While s≥4δc the next is at least (R/(2n))s. The resulting counts lie between (Z−O_R(log n))/log(2n/R) and (Z+O_R(log n))/log(n/(4R)) up to a bounded additive term. Both equivalents agree. There is no numerical cutoff at b=n here.

For fixed d, inclusion-exclusion on the d digits bounded above by b−1 gives

    W(b,d)=Σ_j (−1)^j choose(d,j) choose(floor(d(b−1)/2)−jb+d−1,d−1).

A binomial term below its lower index is zero. Thus W(b,d)∼κ_d b^(d−1) as b grows. The coefficient is positive since W is at least b^d/(d(b−1)+1). Setting Z to 1±ε times the stated Z_fixed equivalent, for fixed 0<ε<1, gives opposite sides of the required width n. This proves the fixed result by monotonicity.

## Two batches with repeated addresses

Use the digit alphabet of the preceding feedback construction, with β=(L−J)A/R, q=1+floor(log₂(1+1/(1.01β))). When Z/log n tends to infinity, q∼Z/log 2. Put t=d−2. The first t uses need not assign distinct addresses. Use each of the q^t words at most h=ceil(n/q^t) times, assigning a different index from 1,…,h within each word.

Compute the t cutoffs as before. An eligible empty participant takes a class as follows.

* If any digit is strictly below its cutoff use the first such coordinate as class.
* If every digit equals its cutoff use the within-word index, from h additional classes disjoint from those t classes.

With a marked holder the only empty participant remains eligible. If both empty participants remain eligible, they cannot share a first strict coordinate by the cutoff lemma. If they both equal the cutoff address their indices differ. Thus t+h≤b suffices. Use the two-coordinate noninteractive scheme of width b on the classes. Assign each class a different digit pair (l,b−1−l), with digits indexed in increasing level order. An ineligible empty participant uses the lowest level in both columns. Each eligible address lies strictly above this pair in at least one coordinate since b≥2. Keep the original holder and unmarked sends of the length construction. Against an eligible or an ineligible empty partner, the receiving site thus has a separating coordinate, with L exceeded strictly. An ineligible site stays empty. The final two uses are simultaneous.

When Z is 1+ε times the proposed feedback equivalent we get

    b q^(d−2) / n  →  (1+ε)^(d−1) > 1.

Since b grows and t is fixed, t+h≤b eventually. This includes t=0 by the empty address convention. The sites use no side information other than their ordinary local observations. The terminal construction stores the opening inputs, applies the local code and then uses the zero-message second-trade ranking rule.

## Refining the adversary's label count

We reduce the constant in the [single-scale diameter argument](PAIRWIRE_PRECISION.md) when Z/log n tends to infinity. At each use retain all worlds with special sites inside a candidate set V, at a common prefix. For terminal ranking reserve a spectator f and choose the opening holder and f as second pair. All senders outside V are fixed at that prefix. As in the earlier proof let W,m,X be the reference weight, mean and excess W−n. Write (wᵢ,vᵢ) for the initially empty and unmarked send and (tᵢ,uᵢ) for an initially empty first participant. Let

    aᵢ=R(1−m)−tᵢ(uᵢ−m),    bᵢ=Rm+wᵢ(vᵢ−m),    sᵢ=aᵢ+bᵢ.

The per-site bᵢ is unrelated to the iteration count b. Use the same three discard criteria, losing at most 69 candidates. The preceding argument for bins of ratio 1.01 with 100 proportions is valid unchanged where invoked below. We show that in total at most

    C* = Z / log(2−40R/n) + O_R(log n)

labels are needed to make each retained class have diameter at most L. In particular C*∼Z/log 2. The bound is uniform over prefixes and candidate sets. The notation means an upper bound on the number of labels rounded up to an integer. It does not imply every label occurs.

### Case 1. The reference is heavy

If X≥4c use the earlier two orientations and bins, replacing η by Rc/(100n) even when δ is tiny. The count is O_R(log n). The diameter estimate in the earlier proof has a strict improvement in its common term,

    3R/(n+3c+5X/8) − R/(n+2c+X)  ≤  J − 2Rc/n².

Indeed the left side decreases in X, and over 0≤X≤4c the magnitude of the derivative is at least ((15/8)/1.055²−1)R/n² > .5R/n². The total allowance 5η/W is now at most .05Rc/n². This proves the required claim for comparisons between types in both orientations. The same-type calculation, which uses η≤R/10000, is unchanged.

### Case 2. The reference is light

Complement all sends if necessary so m≤1/2. Since X<4c, retained sites satisfy wᵢ≤1+c/2. Hence

    bᵢ ≥ cm/2,        R−bᵢ ≥ c(1−m)/2 ≥ c/4,        bᵢ ≤ (R+W)m ≤ 2nm.

For sᵢ≥R/100 the smaller of sᵢ and 2R−sᵢ is at least min(R/100,c/4). Use the old bins starting at this lower endpoint, plus orientation and proportion. This costs O_R(1) labels. For sᵢ<R/100 use the following three ranges.

1. If sᵢ≤η=δRc/(100n), use the old low interval and proportions.
2. If sᵢ>η and sᵢ≤n²m, use the old bins from max(η,cm/2) and proportions. The ratio of endpoints is at most 2n²/c if the interval is nonempty. This costs O_R(log n) labels even when m is extremely small. If m=0 the range is empty.
3. For the remaining sᵢ use only geometric bins of ratio ρ=2−40R/n with no proportion index. There are at most 1+ceil(log((R/100)/η)/log ρ) such bins. This is the only contribution of order Z.

In the last range put τ=R/n≤.01. The estimates bᵢ≤2sᵢ/n and rᵢ=R−tᵢ≤2sᵢ hold because m≤1/2 and sᵢ>n²m. A same-type comparison varies by at most R+.03R in the centered numerator, since all sᵢ,bᵢ here lie in [0,R/100]. In the complementary orientation both s and b differences are at most R/100, with the new s at least 1.99R. Thus the old within-class estimates apply in that orientation. It suffices to control B minus A in the original orientation.

As in the diameter proof write i,p,h for the marked empties and holder in B, j,l for the empty participant and holder in A. The cost of the positive-denominator change is bounded, in units multiplied by W, by 7τ(sᵢ+sₚ), since 3Rrᵢ/(.97W) ≤ 7τsᵢ and likewise for p. The modified A denominator is at least W−2c, and the B denominator at most W+3c. Thus W/D_A≤1+3τ and W/D_B≥1−3τ. Dropping the nonpositive term from bₕ, the remaining excess above J times W is at most

    (1+3τ)(sⱼ+bₗ) − (1−10τ)(sᵢ+sₚ).

If the bin runs from u to ρu this is bounded by

    [(1+6τ)(2−40τ)−2(1−10τ)]u = (−8τ−240τ²)u < 0.

Here (1+3τ)(1+2/n)≤1+6τ. This proves the refined label bound. Old and new bins can be intersected with the indicated ranges. Fix a consistent endpoint convention and reserve separate labels for all nonempty parts.

## Finishing the converse

Use the strongest allowed feedback. At each of the first t=d−2 scalar uses retain a largest surviving label. All those worlds can be given the same reading by the diameter bound. Starting with N=n in the local problem or n−1 in the reserved-spectator reduction for the terminal problem leaves at least

    N/(C*)^t − 69/(C*−1)

candidates. Put Z equal to 1−ε times the proposed feedback equivalent. The ratio of the first term to b tends to (1−ε)^(1−d)>1, since C*∼Z/log 2 and b∼Z/log n. Both b and the candidate count grow without bound. Thus eventually there are more than b candidates, and at least 16, when two uses remain. The localized [two-use theorem](PAIRWIRE_TAIL.md) makes that impossible. This gives the other side of the claimed asymptotic equivalent, by monotonicity in Z.

## Interpretation

At fixed d the critical Z is where the protocol can first handle an exponentially small additional error allowance, measured above J in units Rc/n². A constant-factor change in Z represents an exponential change in that allowance. An equivalent for Z does not give a multiplicative equivalent for exp(−Z). The argument uses unlimited real input precision, exact comparison, deterministic common disturbance and no revealed denominator.

For example take Z=n^α for any fixed α>0. In both models the eventual minimum is floor(1/α)+2. At the integer boundary the logarithmic factors matter. For a fixed integer k≥2 take Z=n^(1/k) (log n)^γ with 1/k<γ<1. Then k+1 uses suffice with feedback and at least k+2 are necessary without it. In fact both counts are exact for all sufficiently large n by applying the same bounds to neighboring fixed budgets. These specializations do not supersede the earlier growing-length result at a fixed fraction of J to G.

## Exact numerical diagnostics

[Length and construction tests](pairwire_frontier.py). Use δ=2^(−p), so Z=p log 2. The [map](metrics/pairwire_frontier_map_001.csv) has 128 cases. A strict lower chain and a dyadic upper iteration enclose every application of P. Termination is accepted only when the next upper image is nonpositive. A second grid with 89 more bits agrees, and exact fractions are checked at short lengths. Precision exponents in the table concern the verification only. At larger d the width is evaluated by integer inclusion-exclusion. The field first is the least tested t using repeated addresses, with −1 for none. Upper is the least of this construction, the original two-batch bound, the three-batch extension when applicable, and the exact noninteractive length. Lower uses [the two-use theorem](PAIRWIRE_TAIL.md).

* In 94 cases the bounds on the interactive answer meet, 30 at two uses and 64 at three. There are 61 strict improvements over the fixed optimum, 28 with matching interactive bounds. The other 34 cases retain differing upper and lower bounds.
* At n=256, R=2, p=40 the iteration gives b=9. Three fixed columns have width 61 and four have width 489. The first adaptive use has 48 letters and no address appears more than six times. Seven classes fit the last two columns. Thus the exact lengths are four and three. At p=1,440 there are exactly 256 levels and the exact lengths are both two.
* The [one plus two implementation](metrics/pairwire_frontier_three_001.csv) enumerates all first cutoff regions on six cases, with 67,000 marked-holder and 13,851,061 outside-holder instances. It verifies the final two coordinates on 7,054,682 eligible receiver instances grouped into 184 distinct ordered class pairs summed over the six settings. Every unordered pair of marked empties is included. Holder multiplicity is folded by status. The diagonal codeword convention is (l,b−1−l). The order checks took 56.9157 and 64.8119 CPU wall seconds.

[Ratio tests](pairwire_tail.py) check [3,888 profiles](metrics/pairwire_tail_ratios_001.csv) from the fine bins. In each of the six parameter settings ratio 2 itself can fail. At a zero reference with full marked-empty weights, give the A empty deficit 2s and both B empties deficit s. The diameter exceeds J by (2/A−2/B)s>0 with extreme holders. Choosing s=R/n³ and δ=2^(−120) suffices on the tested grid. In contrast ρ=2−40R/n gives a strict margin below J on this example. The sign of this small denominator effect matters.

    python -I -B pairwire_frontier.py
    python -I -B pairwire_frontier.py --reverse
    python -I -B pairwire_tail.py
    python -I -B pairwire_tail.py --reverse

All numerical comparisons use the standard library. They are checks after deriving the bounds. No empirical claims about training, perception or machine precision follow.
