# PAIRWIRE | One round of feedback gives the leading length

30 December 2026 UTC. This refines [the feedback bounds](PAIRWIRE_FEEDBACK.md) in two ways. The first batch is sent without knowing which earlier addresses are unresolved. One feedback step between two batches then suffices for an asymptotically sharp leading length. A stronger converse uses a single scale of discrepancies around a common reference mean. No training is involved.

## Results and cost convention

Use the same addressed weighted-mean channel. There are n sites and exactly two local participants. The neutral status is empty and unmarked. Opening bits are local. Senders see neither the identities of other participants nor the weight total. Every reading has a common additive corruption of absolute value at most e. A batch comprises simultaneous scalar transmissions whose sending rules are fixed before any reading from the batch is used. There is no additional feedback channel. The transcript becomes available at the sites at each batch boundary. Charge every scalar transmission even inside one batch.

The number d is the total length for local recovery on one trade, or the total for [terminal scoring](PAIRWIRE_TERMINAL.md) on two unrestricted successive trades, with d counted across both. Put

    R>1,   n≥100R,   c=R−1,   A=n+2c,    B=n+3c,
    g=R/A,   G=2g,    J=3R/B−g,   J<L=2e<G.
    λ=(L−J)n²/(Rc),     δ=min(1,λ),    Z=log(1/δ).

All unlabeled logs in asymptotic expressions are natural. The following orders hold as n grows with R fixed. The error bound may depend on n anywhere in this open gap.

    Noninteractive minimum   Θ(max{2, (log n)/log(2+Z/log n)})
    Interactive minimum      Θ(max{2, (log n)/log(log n+Z)}).

More precisely whenever H=(log n)/log(log n+Z) tends to infinity, the interactive minimum is **(1+o(1))H**, and two batches suffice to achieve that leading term. In particular at any fixed fraction of the gap from J to G the leading length is log n / log log n with feedback and log₂ n without. The gap itself has width 3Rc/(AB), of order n^(−2) at fixed R. This is not a statement about a fixed positive error or a fixed fraction of G below one. The **exact** noninteractive answer, including at the endpoints, is in the [length proof](PAIRWIRE_LENGTH.md).

## Two batches

Set β=(L−J)/g, q=1+floor(log₂(1+1/(1.01β))) and k=ceil(log base q of n). Here q≥2. Assign distinct k-digit addresses over q letters. For letter a use level

    u(a)=1.01β(2^a−1),       0≤a<q.

All levels are at most one and u(a+1)>β+2(A/B)u(a).

The first batch has one scalar per digit. At a digit, both marked sites and any unmarked holder have weight R. Others have weight one. A marked empty sends one minus its level, an unmarked holder sends one, and others send zero. If the holder was marked and i was the only marked empty, the clean mean is g(1−uᵢ). Otherwise the two marked empties i,p give a clean mean of (R/B)(3−uᵢ−uₚ).

From a common corrupted value y compute t=(g+e−y)/g. In the first case t≥uᵢ. In the second case t≤β+(A/B)(uᵢ+uₚ). Write m for the largest letter with level at most t, using −1 if there is none. Thus in the first case the sole marked empty's digit is at most m. In the second case **the two marked empty digits cannot both be strictly below m**. Otherwise the last bound on t would give t<u(m). The convention includes equality at a level.

Call an address eligible if its digits are all at most the corresponding m. Assign each eligible site a class by the first digit where it is strictly below m, or a final class if equal throughout. There are k+1 classes. If two marked empties are both eligible they must have different classes. A shared first-strict position is impossible by the previous argument. Two distinct addresses cannot both equal the whole string of cutoffs.

In the second batch use an incomparable family of binary words on the k+1 classes, with length d₀(k+1) from the [addressed construction](PAIRWIRE_ORDER.md). Ineligible sites are assigned the all-ones word. Each marked empty sends one with weight R on the support of its assigned word. An unmarked holder sends one with weight R throughout. All other transmissions are zero with weight one.

An ineligible marked empty knows it remains empty. An eligible marked empty inspects only the second-batch coordinates outside its own support. If the holder was marked all those clean values are zero. Otherwise the other marked empty has some one on those coordinates, including when it is ineligible. Together with the unmarked holder that gives a clean value G. Threshold at g. All users know how to update, and no site is identified by a separate signal. This costs

    k + d₀(k+1)

uses with just one opportunity to adapt. The second batch can be smaller for particular cutoff strings but no early termination is required. The same upper bound works for the terminal task by doing the first-event calculation, then using a local score rule.

## Feedback converse with a single scale

Permit arbitrary dependence on all earlier common readings. Restrict the next step to worlds with all special sites inside a set V, conditional on the same corrupted transcript. Sites outside V are fixed at this step. They may include the virtual last partner of the terminal-score reduction.

Compute a reference configuration with every site in V unmarked and initially empty, called E below, leaving all outside senders fixed. This is an analytical reference, not a required world. Write W for total reference weight, m for its weighted average and X=W−n. For a site in V write (wᵢ,vᵢ) for the E weight and message and (tᵢ,uᵢ) for its marked, initially empty status M, all at the given prefix. The original holder may send in any way. Use the nonnegative quantities

    aᵢ = R(1−m) − tᵢ(uᵢ−m),     bᵢ = Rm + wᵢ(vᵢ−m),     sᵢ=aᵢ+bᵢ.

Both aᵢ and bᵢ lie in [0,R]. Complementing all messages, including outside V, replaces m by 1−m, aᵢ,bᵢ by R−aᵢ,R−bᵢ, and sᵢ by 2R−sᵢ. Relative to the reference, changing E to M increases the centered numerator by R−sᵢ. A holder h increases it by R−dₕ−bₕ, where dₕ=R(1−m)−w(v−m) in [0,R] depends on its actual send (w,v).

Discard sites meeting any of the following three strict inequalities.

    wᵢ−1 > X/8,    wᵢ vᵢ > Wm/32,    wᵢ(1−vᵢ) > W(1−m)/32.

The three lists have lengths at most 7,31,31, so at most 69 sites are discarded. The restrictions are symmetric under complementation. No sender learns the lists.

Set η=δRc/(100n) and

    C=200(1+ceil(log base 1.01 of (R/η))).

For each site record the choice of orientation giving sᵢ≤R (a deterministic convention on equality). Bin this smaller sᵢ using one low interval from zero to η and consecutive intervals of endpoint ratio at most 1.01 up to R. Use one endpoint convention throughout. Also record which of 100 equal intervals contains bᵢ/sᵢ in this orientation, using zero at sᵢ=0. There are at most C signatures. Within one class, take reference values s,b at any member. In either **common** orientation,

    |sᵢ−s|≤.01s+η,       |bᵢ−b|≤.02s+η.

Indeed the ratio within a positive bin gives the first inequality, and the proportion error adds at most .01s to the second. For the low interval use the absolute bound η. Differences do not change on complementation and the larger s is at least as permissive as the smaller one.

### Comparing two supported worlds

All special positions of each world are in the same signature class. Type A means the holder is marked. Type B means the holder is unmarked. Given the reference, each clean mean is m plus the following centered numerator divided by the actual total weight.

    A     2R−dₕ−bₕ−sᵢ
    B     3R−dₕ−bₕ−sᵢ−sₚ.

Every denominator lies between W−3c and W+3c, hence within [.97W,1.03W]. Two worlds of the same type have centered numerators of absolute value at most 3R differing by at most 1.10R. Use the bounds on b and s with s≤2R and allow a full R for the holder. Their means differ by at most

    (1.10/.97 + 18c/(.97² W)) R/W < 1.34R/n < J.

For a cross comparison take B minus A and allow a common complementation. To upper bound the difference replace the B holder by a send of one with weight R, the A holder by zero with weight R. The reference is unchanged. Thus dₕ in B becomes zero, dₕ in A becomes R. In the following notation i,p,h belong to B and j,l to A. Write Dₐ,Dᵦ for the resulting denominators. The difference is

    3R/Dᵦ − R/Dₐ + (sⱼ+bₗ)/Dₐ − (sᵢ+sₚ+bₕ)/Dᵦ.

Here Dₐ≤W+2c. Let rᵢ=R−tᵢ, rₚ=R−tₚ. Then

    D′=Dᵦ+rᵢ+rₚ=W+3c−(wᵢ+wₚ+wₕ−3) ≥ W,
    D′ ≥ n+3c+5X/8.

The last bound uses the first discard criterion. Therefore

    3R/D′ − R/Dₐ ≤ 3R/(n+3c+5X/8) − R/(n+2c+X) ≤ J.

The right expression decreases in X≥0. Its derivative is negative since 15/8>1.03² and the first denominator divided by the second is at most 1.03.

The cost of using Dᵦ instead of D′ in the positive fraction is at most .18(sᵢ+sₚ)/W. For each involved marked empty i, it suffices to show

    3R rᵢ/(.97W) ≤ .18 sᵢ.

If W(1−m)≥18R, use sᵢ≥aᵢ≥(1−m)rᵢ. Otherwise m>.82 and bᵢ≥Rm−wᵢ(1−vᵢ)>(.82−18/32)R by the last discard condition. The left side is at most 3Rc/(.97n). This proves the estimate in both cases.

Multiplying the remaining excess above J by W, the bound is now

    1.04(sⱼ+bₗ) − .79(sᵢ+sₚ) − .97 bₕ ≤ −.40s + 5η ≤ 5η.

For the last inequality substitute the two within-class variation bounds and use b≤s. Thus the diameter of all valid means on this retained class is at most J+5η/W < L, including the comparison in reverse. The adversary may give **one** corrupted value to every world, the midpoint of the two extreme means. The use of an unobserved denominator is essential.

### Iteration

Start with n candidates (or n−1 using the virtual last partner of the terminal reduction). Keep a largest remaining signature at each reading. Its size is at least the previous size minus 69, divided by C. After d uses starting with N sites the lower estimate is

    N/C^d − 69/(C−1).

If N>4 C^d, the construction never runs out of sites and still has at least three after the last use. The receiver can face two different required outputs at one common transcript. We obtain

    d ≥ log(N/4) / log C.

This is a statement about every deterministic interactive protocol. The reference weights and the class partition may depend on the entire common prefix. The feedback construction uses neither object.

## Deducing the two length scales

For fixed R, C is of order log n+Z, as is q in the two-batch protocol. Indeed 0<λ<3n²/(AB)<3 and β=λ c A/n². The pointwise one-use obstruction supplies the lower bound two. The other lower bound has denominator log(log n+Z)+O(1). The upper is k+d₀(k+1), where k=ceil(log n/log q). The extra d₀(k+1) costs O(log(k+1)). This proves the uniform order and the leading equivalent when k tends to infinity.

For the noninteractive formula use [P and b](PAIRWIRE_LENGTH.md). For λ≤1,

    Rc/n ≤ P(R) ≤ 4Rc/n,
    (R/n)s − 2δ Rc/n ≤ P(s) ≤ (4R/n)s − δ Rc/n      for 0 ≤ s ≤ c.

These follow by substitution, using 1−m(s)−L ≥ .97 in the length formula. For s≥4δc the next term is at least (R/(2n))s. For s≤δc/4 it is nonpositive. For λ≥1 the count is already b=2, by applying the upper bound at λ=1 and monotonicity in L. Equivalently the required order on two levels can only lose edges as L grows. Thus for fixed R and large n the number of levels is of order 2+Z/log n, without a cap at n for this estimate. Indeed one multiplies by at most 4R/n until below δc/4 for an upper count, and by at least R/(2n) while above 4δc for a lower count. A code of d digits has at most b^d words. In the other direction append the digitwise complement to every distinct word of length ceil(log n/log b), giving equal total and hence an antichain. This proves the stated order. The one-use obstruction remains in force even for enormous b.

These length equivalents do not compare a measured neural loop with a deployed device. They count common scalar uses with arbitrary real-valued local computations, a worst-case absolute error per value, and no receipt cost other than the scalar count. If λ becomes extremely small, implementation precision is an important additional constraint.

## Verification

[Exact rational program](pairwire_precision.py) verified in 19.0893 and 19.228 seconds on a local CPU with reversed settings. No sampling of error values.

* [85 small settings](metrics/pairwire_precision_batch_001.csv). Includes small populations outside the converse range. Here part gives (L−f(R))/(G−f(R)), since the direct construction does not require that f(R) be the anonymous optimum. At each digit intersect the full closed error interval with the partition induced by the message levels. A second implementation checks both endpoints by binary search. Across 28,021 digit/cell comparisons and 6,390,457 complete cutoff strings with their input cases, including repeated strings, every required branch gave the right structural decision. The second batch uses exact clean-value separation 0 versus G. The counts aggregate equivalent choices of the holder by status. They are not trials sampled from a distribution.
* [Rate examples](metrics/pairwire_precision_rate_001.csv) for R=2 and L=G−Rc/(2n²), with populations up to 2^2048. Arithmetic sizes only. The lower field is the integer implication of the signature and one-use bounds for local recovery, **not** a matching finite proof in general.
* [48 parameter sets](metrics/pairwire_precision_slack_001.csv) check the main algebraic estimates. The p column gives δ=10^(−p). Recomputing constants cannot replace the proof.

    python -I -B pairwire_precision.py
    python -I -B pairwire_precision.py --reverse

A [separate implementation](pairwire_columns.py) checks that the proposed reductions actually increase or preserve the separating gap on the exercised columns. Of [57,344 configurations](metrics/pairwire_precision_reduction_001.csv), 1,427 exceeded the anonymous gap in the chosen direction and 143 reached the addressed gap after the reduction. It also builds [612 signature classes](metrics/pairwire_precision_groups_001.csv) with at least three surviving sites and evaluates 359,360 holder, placement and weight combinations. Their diameter is at most J+5η/W in all cases. Equality to J occurs 28 times and 12 classes exceed J. These last cases explain why dropping the positive allowance from the proof would be invalid. Timings in the two orders were 80.5956 and 80.3848 seconds.

    python -I -B pairwire_columns.py
    python -I -B pairwire_columns.py --reverse

[Exhibit calculations](pairwire_exhibits.py) check the table values, finite width calculations, message levels and example curves used for reporting. All software here uses the standard library only.
