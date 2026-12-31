# TILTPRISM | Do products with three or more letters need a staircase?

31 December 2026 UTC. Mathematical follow-up to [the binary problem](TILTTHREE.md) and [the sharp bound at powers of the alphabet](TILTRANK_PROOF.md). The binary problem suggested three families of costs. A fixed alphabet with at least three symbols also allows a choice of how many letters are free at each site. We expect this change to eliminate two of those families in the eventual extremum.

## Problem and prediction

Fix an integer q≥3. Let n independent letters have arbitrary discrete laws on q symbols and cap the number of words of probability at least exp(−H) by M, including every tie, where H is the entropy in nats. Write r=floor(log_q M), d=n−r. A box is specified by integers b_i in {1,...,q}. It has B=∏ b_i points. Assign cost zero to b_i letters at each site and one to the rest. The candidate value is

    U(b) = inf_{0<y≤1} ∏ [b_i+(q−b_i)y] / y.

Our proposed theorem is that, for all sufficiently large d depending only on q, the **exact supremum** of exp H equals the largest U(b) among B≤M. We make the same prediction for the auxiliary exponential sum inf_{t≥0} exp(t) ∏_i sum_j exp(−t x_ij), where x_ij are nonnegative letter costs with each site's minimum zero. In this auxiliary question cap at M the number of words of summed cost **strictly** less than one. No explicit threshold on d and no all-d statement is proposed. Both q and the uniform reference on all q^n words are fixed in each theorem.

The leading value should be e (q−1) d M (1+o(1)) if both d and M tend to infinity, even along sequences where one grows arbitrarily slowly compared with the other. At fixed M replace M in that expression by the greatest product of integers between 1 and q not exceeding M. We will also investigate whether choosing the largest feasible product alone always suffices. It need not. A product with fewer intermediate sizes may be better.

A possible route adapts the half-probability tilt of the binary proof. Approximate a large count from below by powers of q and one multiplicatively independent number with only a vanishing fraction of the d sites used at intermediate sizes. This leaves little room for alternative large jumps. Recover integer feasibility using several permutations of the letters rather than binary complementation. Treat the regimes of bounded and unbounded caps separately.

## Finite challenges

Fixed before running TILTPRISM. Use integer counts and rational or outward-rounded optimization certificates, independent forward and reversed traversals and strict denominators. Include failed predictions.

* Generate every multiset of site types (site = q sorted costs with minimum zero on the specified mesh). For q=3 use costs j/3, n=4,...,10. For q=4 use costs j/2, n=4,...,9. For q=5 use costs j/2, n=4,...,6. Count all strictly passing words m in two ways. Where d≥3 at M=m compare the optimized sum with the best box under that cap. Report exact shape coincidences, excessive and unresolved values separately. These finite tests can miss other costs.
* Compare box candidates for all q=3,4,5 at all n from 3 through 34. At every distinct achievable box size B with d≥3 take M=B. Does an earlier, strictly smaller box beat all boxes of size B? Does a power of q ever lose at its own cap? Compare at equal sizes after compressing a pair of two-letter sets to one free symbol and four when q≥4. Count ties separately. These calculations compare the constructions only.
* For q=3 compare the best boxes on the extended sequence d=4,8,16,32,64,128,256, r=2,8,32,64,128 and M=floor(q^r(1+j/8)), j=0,...,15, as well as M=q^(r+1)−1. The leading observation concerns the approximation as both variables diverge. This grid alone does not establish any limiting formula.
* Check counts by direct summation on small instances, signs of derivatives and inclusion in the objective intervals using exact rationals, and the cost threshold of genuine laws near limiting tilts. Budget 3,600 seconds for each traversal with one local CPU thread, no model fits, no private data, no new paid work and public output below 32 MiB. No overlap test will be counted as proof of equality.
