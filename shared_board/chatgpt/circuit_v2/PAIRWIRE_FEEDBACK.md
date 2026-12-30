# PAIRWIRE | The feedback cost of reliable exchange

30 December 2026 UTC. This follows the [noninteractive theorem](PAIRWIRE_ORDER.md). We keep exactly the same addressed channel and opening assumptions. We now allow every sender to use the **common corrupted values** heard so far within the exchange. One use is one scalar, regardless of how many sites contribute. Sites have different predetermined addresses but no message tells a site who is trading with it. There is no separately usable multiplier, group label, timing signal or shared answer.

## Result

Fix R > 1. Let c = R−1 and G = 2R/(n+2c). In the band

    G − Rc/(2n²) ≤ 2e < G,    n ≥ 100R,

the number of broadcasts needed to restore all sites' bits after a real exchange is of order **log n / log log n** with feedback, versus order **log n** without it, as n tends to infinity. These are worst-case zero-error rates in the displayed shrinking band. The error sequence may adapt. They are not asymptotics for a fixed absolute error or even a fixed fraction of the largest tolerable error. Identifiers are essential for the comparison. Anonymous sites already have a strictly lower tolerable radius.

The noninteractive count is exact in this band. Indeed use λ=(1+R)/2 in the [heavy-column argument](PAIRWIRE_ORDER.md). The two losses relative to G are

    (c/2)(n−2) / ((n+2c)(n+3c/2)),    Rc / ((n+2c)(n+5c/2)).

Each exceeds Rc/(2n²) here. The antichain family size lies between 2^d/(d+1) and 2^d. This gives the stated logarithmic order.

For feedback the following explicit lower and upper estimates suffice. Write

    ζ = c/(1000Rn),   B = 1 + ceil(log base 1.01 of (1/ζ)),   K = 16B⁴,
    α = c/(n+3c),    q = 1 + floor(log base 2 of (1 + 1/(3α))).
    log(n/4) / log K   ≤   d   ≤   2 ceil(log base q of n) + 1.

For fixed R both B and q grow on the order of log n. The constants are not claimed optimal. The upper bound holds for every n ≥ 4 and 2e < G. Use the smaller of this count and the earlier noninteractive count. Small problems can favor the latter. When R=1 the original one-use bit code applies and the formulas using c in a denominator are unnecessary.

## An adaptive protocol

Give each site a distinct word of length L = ceil(log base q of n). Its letters range from 0 to q−1. A letter a has level

    ℓ(a) = 3α(2^a−1) ∈ [0,1].

Consecutive levels satisfy ℓ(a+1)=2ℓ(a)+3α. Initially all identifiers are candidates. A marked holder goes empty after the event, an unmarked site stays as it was. Only marked empty receivers need decide. Keep every input fixed until the end, even if a site has already decided. All sites send as prescribed in every column, including decided sites.

At a letter use the following two broadcasts. Put g = R/(n+2c)=G/2. Write A for the case that the holder was marked, B for the case that it was unmarked. A marked empty receiver should take the record in A only.

1. Both marked sites have weight R. Every unmarked holder has weight R. All other sites have weight one. A marked empty site j sends 1−ℓⱼ, an unmarked holder sends one and others send zero. Write y for the received noisy mean. All sites compute t=2−y/g. In A with empty receiver j the clean mean is g(1−ℓⱼ), so t > ℓⱼ since e<g. In B with two marked empties j,k it is g(1−α)(3−ℓⱼ−ℓₖ). Hence t < 3α+ℓⱼ+ℓₖ. At least one of the two marked empties is in H = {i : 2ℓᵢ+3α ≥ t}.
2. Only marked empty sites in H and an unmarked holder send one with weight R. Others send zero with weight one. Any marked empty receiver outside H distinguishes A from B. In A the clean mean is zero. In B exactly two send one, giving G. Threshold the noisy value at g. A receiver whose level is at least t already knows it faces B.

The remaining possible unresolved receivers are in H with level strictly below t. There can be at most one such letter. Its interval for t is (ℓ, 2ℓ+3α], disjoint from every other letter's interval, even at shared endpoints. Intersect the public candidate set with that letter, or the empty set if absent. Sites outside the new set have made a correct decision whenever needed. Two marked empties can have different times of decision. The procedure does not need to announce who has decided.

After L such rounds at most one candidate remains. Use one last broadcast of the second kind with the complement of the remaining candidate set in place of H. If a receiver remains, in B its partner must be outside that singleton. In A only the remaining receiver could be marked empty. Thus its clean readings are again zero and G. The procedure works with a predetermined clock, no stopping signal and one live transcript. After every exchange the exact bit state is restored. An inactive flag can preserve it without an exchange.

The second broadcast and update of the candidate set use only the classification of t by the level boundaries. This needs at most 2q+2 possible branches per first value, including the distinct boundary cases. On a boundary t=ℓ(a+1), the earlier letter can remain and the next is already excluded by the strict inequality. Exact receipt of the same noisy value at all senders is part of the channel.

## A large class whose worlds can still agree

Here is the converse. Restrict the first real exchange to a set V of possible sites for the holder and the two marks. They may overlap. Use every placement supported inside V. The other n−|V| sites are unmarked and empty. Suppose all those worlds have a common corrupted history so far. Even senders with arbitrary feedback rules now have well-defined messages v in [0,1] and weights w in [1,R] at each possible local status.

At each site consider only two of these local statuses, marked empty M and unmarked empty E. Group the sites by the following bins for EACH status. Divide [0,1] into a low interval up to ζ and successive intervals with endpoint ratio 1.01 until reaching 1. Put shared endpoints in exactly one interval. At most B intervals suffice. Bin both v and 1−v in that partition. Bin both w/R and (R−w)/c. Each of the resulting two one-dimensional refinements has at most 2B intervals, using one consistent endpoint convention, for example left-closed for increasing arguments and right-closed for decreasing ones, including the extremes. Hence at most (2B)⁴ = K signatures suffice.

Two senders of the same status in one signature satisfy, in either order,

    |v−v'| ≤ .01,       |w−w'| ≤ .01c,       w ≤ 1.01w',
    a ≤ 1.01a' + ζ        for a = v or 1−v,
    R−w ≤ 1.01(R−w') + cζ.

These follow by ratios within each positive bin and absolute control in the lowest bin. In particular w/R ≥ 1/R > ζ. No constraint is needed on how the original holder sends at either mark.

**Claim.** Take any one signature class W with at least five sites. The clean means across all worlds supported inside W have diameter at most G−2Rc/n². Consequently the adversary can send a single value compatible with every one of those worlds.

For the proof take any two worlds. First suppose either both holders are marked (type A) or neither is marked (type B). Match their sites by status, keeping every site outside the union of the two sets of special positions fixed. The union of holders and participants contains at most six sites. There is one matched holder and at most five other comparisons of sites within a signature. If m is the mean in the first world, subtract it from both means before comparing numerators. The holder contributions w(v−m) differ by at most R because both lie in [−Rm, R(1−m)]. Each remaining pair differs by at most .01R+.01c ≤ .02R. Divide by the second denominator, at least n, to get 1.10R/n. This is less than G−2Rc/n² for n ≥ 100R.

## The cross comparison

It remains to compare an A world with a B world. Bound the B mean minus the A mean. Complement every message to cover the opposite sign, since the bin inequalities are symmetric under this change. Select exactly five sites of W containing the union of the two sets of special positions, now of size at most five. Every other site has the same message and weight on both sides, so can be represented by its total weight H ≥ n−5 and a single mean in [0,1]. Write S=H+5 ≥ n. All denominators lie in [S,S+5c] with S+5c ≤ 1.05S. The class counts in A are one marked holder, one M and three E sites. In B they are one unmarked holder, two M and two E sites. We use an upper bound, so may relax any repeated-site equalities.

Set the A holder's value to zero and the B holder's to one and both weights to R. This only increases the difference. Next set all M values to one and all E values to zero. To see the cost, let Dₐ,Dᵦ be the current denominators. For M let m be the smallest w(1−v) across its occurrences. Any such term is at most 1.01² m + Rζ. The original difference minus the changed one from this class is at most

    (1.01² m+Rζ)/Dₐ − 2m/Dᵦ ≤ Rζ/S.

For E use the smallest wv as m. The corresponding upper bound is

    2(1.01² m+Rζ)/Dᵦ − 3m/Dₐ ≤ 2Rζ/S.

Only the two extremes of the common outside mean are needed because the expression is affine in it. Let x,y be the average M weights in A,B respectively, and u,v the average E weights in A,B respectively. Here v denotes a weight, no longer a message. The bin inequalities hold for the two averages of any one status because they hold pairwise and are affine in the two weights.

### Outside mean zero

With the replacements, the difference is

    (R+2y)/(H+R+2y+2v) − x/(H+R+x+3u).

Replacing u by v costs at most 3R(.01c)/S² by the difference of reciprocals. Now replace x and y by R. The old value minus the new value is at most

    (R−x)/S − 2(H+2v)(R−y)/(S+5c)² ≤ cζ/S.

Indeed H+2v ≥ .97S, 2(.97)/(1.05)² > 1.01 and R−x ≤ 1.01(R−y)+cζ. At x=y=R the difference becomes

    3R/(H+3R+2v) − R/(H+2R+3v).

It decreases in v. The derivative is at most (−6/(1.05)²+3)R/S². At v=1 it also decreases in H since its derivative is at most (−3/(1.05)²+1)R/S². Here and below these derivative comparisons use the current S at every point. The resulting upper bound excluding replacement costs is

    G − 3Rc/((n+2c)(n+3c)).

### Outside mean one

Now the difference is

    (R+3u)/(H+R+x+3u) − 2v/(H+R+2y+2v).

Replacing x by y costs at most 4R(.01c)/S². Replacing u and v by R gives an upper bound up to

    −3(H+y)(R−u)/(S+5c)² + 2(R−v)/S ≤ 2cζ/S.

Indeed H+y ≥ .96S and 3(.96)/(1.05)² > 2.02. What remains is

    4R/(H+4R+y) − 2R/(H+3R+2y).

It is nondecreasing in y since the first denominator is at least the second and the two derivative numerators have equal magnitude. Set y=R, then H=n−5, giving

    2R/(n+5c) = G − 6Rc/((n+2c)(n+5c)).

### Closing the induction

All costs together on either side are bounded by 3Rζ/S + .04Rc/S² + 2cζ/S ≤ .045Rc/n². In both cases the displayed loss from G exceeds 2.8Rc/n² under n ≥ 100R. The claimed diameter follows, with slack. This proof compares formulas that may share sites. Allowing a site to take different extremizing values where it occurs twice can only give a larger bound.

Begin with all n sites. Before each received value retain a largest signature class inside the previous set. If n > 4K^d, every retained set has at least five sites, including after d rounds. The diameter claim allows the midpoint of the minimum and maximum clean means at each round. Its distance to each possible mean is at most e. This maintains a common received history regardless of feedback. At termination pick a marked empty receiver and a partner in the retained set. Compare the partner holding the record with an unmarked third site holding it. The receiver has the same local information yet needs two different bits. This proves n ≤ 4K^d.

The lower bound concerns exact local recovery. It gives no lower bound of this order for output ranking alone. It also uses independent choices of a bounded perturbation at each communication, rather than a budget on the total disturbance. The comparison counts communications and imposes no limit on the complexity of local computations.

## Checkable examples and computation

* At n=256 and R=2 take 2e=4/258−1/65,536. The noninteractive minimum is 11 because the two successive middle binomials are 252 and 462. The adaptive alphabet has seven letters, so three digits address all 256 sites. Seven transmissions suffice. This is an upper bound for feedback. The asymptotic converse gives only a very weak numerical bound here.
* At n=2^64, R=2 the same comparison is 68 versus at most 23. [Length table](metrics/pairwire_feedback_rate_001.csv) is arithmetic only, including some lengths much too large for instantiation. The old column gives the noninteractive count in the proved band and new the adaptive construction. Where band is zero, the counts are sufficient but the order comparison is outside the stated assumptions. The lower column gives only the signature count bound. It can be improved trivially using the fact that a single transmission cannot exploit feedback.
* The [one-letter checks](metrics/pairwire_feedback_letters_001.csv) cover 120 combinations of n and R, including n=256 and R=2. Each first scalar is allowed to range over its full open perturbation interval with radius g. Enumerate every intersected t-region, retaining the left-open, right-closed convention. Decisions after the second broadcast use both limits of the open interval. Across 199,601 case and region comparisons the program found 13,358 possible continuations. This counts discrete branches, not samples from a probability law. Both statuses and every letter, including equal letters, were checked. There are at most q+2 distinct t-regions including the two exterior ones.
* The [transcript check](metrics/pairwire_feedback_transcripts_001.csv) goes from the first letter through the final comparison on each of 15,500 actual opening and mark assignments, across six sizes up to 16 and five R values. It keeps the possible public sets of sites still under consideration, coalescing histories that have the same set at a given digit. It checks 432,507 transitions and 28,550 unresolved receivers at the last comparison, with no failures. The continuation code does not rely on the first-pass exam of neural cells.
* Rational [constant checks](metrics/pairwire_feedback_inequalities_001.csv) cover 21 settings inside the proof range. The last three columns measure residual gaps after the conservative costs and the costs themselves in units of Rc/n² multiplied by 10^10, rounded down. These are checks of proof arithmetic, not data about a random population of networks.

[Source](pairwire_feedback.py). Independent runs with the order of parameter combinations reversed agreed. Times were 15.8953 and 15.1612 seconds on the local CPU with no external services.

    python -I -B pairwire_feedback.py
    python -I -B pairwire_feedback.py --reverse
    python -I -B test_pairwire_feedback.py

The strict margin matters for implementation. For the example with 256 sites the remaining absolute error headroom to g is just 1/131,072. Additional quantization and transmission errors must fit inside the total budget. A separate perturbation per receiver, an observed denominator, bounded-state local circuits or a ceiling on the precision of the output alphabet can change the task. The result measures common broadcasts. It implies neither lower latency of a fitted learner nor increased skill on ordinary language.
