# PIVOTGAIN. How much does keeping both pivots matter?

An analytic and numerical follow-up to [ODDSWIRE](ODDSWIRE.md).
[SECONDWIRE](SECONDWIRE.md) corrected the first-pivot restriction in an
earlier coefficient calculation. This note finds the largest impact of that
correction over **all** horizons as the common flag probability tends to zero.
It also gives exact finite maximizers at 35 stated probabilities. The objective
is the coefficient of a probability, in the large-population expansion, not a
percentage accuracy. There are no neural weights in this calculation.

## Statement

Let R₁(T,q) be the optimal expected penalty when the first exchange must
be the pivot and R(T,q) the value with both choices. Put V=R₁−R.
With λ=(T−1)q we have, for q decreasing to zero,

    sup_{T≥1} |V(T,q) − V*(λ)| = O(q),
    V*(λ) = 16 exp(−λ) ∫₀^λ (λ−x) max(0,−F(x)) dx.

Here F is the [rare-execution limit](ODDSWIRE.md#the-three-limiting-crossings).
The function V* strictly increases to a unique maximum and strictly decreases
thereafter. Its turning point and maximum lie strictly between the printed bounds.

| Quantity | Lower | Upper |
|---|---:|---:|
| λ at maximum | 2.24429574940 | 2.24429574941 |
| V* at maximum | 0.12838173655 | 0.12838173656 |
| Total area under max(0,−F) | 0.07640566791 | 0.07640566792 |
| First moment of that area | 0.09580050383 | 0.09580050384 |

Thus the maximum difference of the coefficients tends to about 0.12838.
Every maximizing horizon has qT tending to about 2.24430. In particular the
largest effect is in a regime with an order-one expected number of trades.
An execution may not occur at all in a particular trial. We compare rules
before observing the flags. We do not condition on the second execution here.

This is compatible with the exponentially small difference at fixed q as T
tends to infinity. The uniformity above concerns the coefficient alone. To
infer a statement about actual optimized tracking probabilities one must also
bound the population remainder, for example by [KEELWIRE](KEELWIRE.md).
A correction of this order is separable in the expansion under T³=o(n).

## Proof of uniformity

Write r=1−q. Let E_m=r^(−m)(J2−J1)/4 at the second execution with m dates
remaining. The chance that the second execution occurs at that index is
(T−m−1)q² r^(T−m−2) for 0≤m≤T−2. The time-dependent geometric factors
cancel in the saving. With (y)₊=max(y,0), for T≥2,

    V(T,q) = 16 r^(T−2) q Σ_{m≥0} (λ−mq)₊ (−E_m/4)₊.              (1)

For fixed q, the cost difference has finite support on its negative part
by ODDSWIRE. Hence beyond the last contributing index the saving is a
geometric sequence times an affine function of T. When nonzero its
successive ratios there strictly decrease toward r. This is enough to bound
the entire tail after finding its first strict decrease.

For small q, all terms with strict gain lie in mq≤12/5 by convergence of
the last crossing to 2.32234…. On this compact set

    E_m/4 = F(mq) + O(q).

Indeed w=q/(1−q) differs from q by O(q²) and mw−mq=O(q) on this set.
Use the formula (1) of ODDSWIRE. The exponential approximation has
error O(q) uniformly on the grid. Clipping does not increase that error.
Only a bounded number of indices enter the sums. Binomial powers are
falling factorials with a bounded number of factors. Comparing each
factor to its continuous counterpart costs O(q). Near the diagonal,
where the binomial coefficient is zero because there are too few trials,
the corresponding positive power is O(q) as well. The integrands are
uniformly Lipschitz, so the Riemann sums have error O(q). These same
facts show F is Lipschitz on that interval, also at all its clipping points.

Consequently the sum including q in (1) differs from the proposed integral
by O(q(1+λ)). Also

    |r^(T−2)−exp(−λ)| ≤ C exp(−λ) q(1+λ)

for sufficiently small q≥0 and T≥2. To see this write
r^(T−2)=exp(−λ) exp(q) exp(−(T−2)[−log(1−q)−q]).
Use 1−exp(−u)≤u for u≥0 and −log(1−q)−q=O(q²).
The integral is O(1+λ). All remaining factors of 1+λ are absorbed by
the exponential. This proves uniformity, including T=1 where both sides
vanish. It implies convergence of grid maxima by continuity. Since the
limiting maximum below is strict and the function vanishes at infinity,
any maximizing sequence must converge to its location in the scaled variable.
A first-difference argument below sharpens the location error to O(q).

## Certifying the maximum

Put p=(−F)₊, Q₁(x)=∫₀ˣ p(t)dt and Q₂(x)=∫₀ˣ (x−t)p(t)dt.
Then V*′(x)=16 exp(−x) D(x), where D=Q₁−Q₂. For 0<x≤1, D>0 since
1−x+t>0 on 0<t<x and the first strict interval starts at zero. Beyond
12/5 there is no additional mass and D decreases linearly with nonzero
negative slope. The two Q functions are nondecreasing. Thus
Q₁(a)−Q₂(b) and Q₁(b)−Q₂(a) bound D on each closed interval [a,b].
The [17-cell proof](metrics/pairwire_pivotgain_intervals_001.csv) checks
positivity between 1 and 2.24, negativity between 2.25 and 2.4, and
D′=p−Q₁<0 throughout [2.24,2.25]. For this last test use

    p(x) ≤ max(0, (2−exp(2.24))/4 + I(2.25)).

Here I is the ramp integral in ODDSWIRE and Z≥0. The three claims suffice
for uniqueness. Bisection and endpoint evaluation give the table of
[enclosures](metrics/pairwire_pivotgain_peak_001.csv). For a bracket [a,b]
on the maximizer, bound the maximum below by 16 exp(−b) Q₂(a) and above
by 16 exp(−a) Q₂(b). The area is Q₁(2.4) and the moment is 2.4 Q₁(2.4)−Q₂(2.4).

### Checking the integrals

Let Z(u)=exp(u)−5/4−3u/4, u_i solve Z(u_i)=i for i≥0, and put u_{−1}=0.
Write J_h for the h-fold integral of **−F without clipping its sign** from
zero, for h=1 or 2. The term min(Z,0) starts at −1/4 and has derivative
exp(u)−3/4 until u₀. Integrating it and the other ramps gives

    J_h(x) = [x^h/h! − exp(x) + Σ_{t=0}^{h−1} x^t/t!]/4
      + Σ_{i=−1}^7 ∫_{u_i}^{min(x,u_{i+1})}
              (exp(u)−3/4) (x−u)^(h+i+1)/(h+i+1)! du,

for x≤2.4, dropping empty intervals. Each integral uses the increasing
primitive and rational endpoint enclosures of ODDSWIRE. For a positive
piece [a,b]⊂[0,x] of −F, its contributions to Q₁ and Q₂ are respectively

    J₁(b)−J₁(a),
    J₂(b)−J₂(a) + (x−b)J₁(b) − (x−a)J₁(a).

Twelve more bisections of each printed crossing suffice for the two
interior pieces to omit length below 10^(−17). Since all clipped inputs
lie in [0,1], I(x)≤exp(x)−1. Thus |F|≤16 and the error from omission in
either Q is below 40×10^(−17). It is one-sided, as only positive mass is
omitted. [Implementation](pivotgain.py). All comparisons in this proof
use rational enclosures. A separate midpoint calculation in the tests is
only a diagnostic.

## Eventual discrete shape

The two separated intervals of strict pointwise improvement could suggest
two peaks in the gain before observing the flags. For all sufficiently small
q the actual gain as a function of integer horizon T has a single peak,
possibly attained at two adjacent integers. More precisely all maximizing
horizons satisfy T=λ*/q+O(1), where λ* is the unique maximizer above.

Set p_m=(−E_m/4)₊. For λ=(T−1)q let A_T=q Σ_{m≤T−1} p_m and
B_T=q Σ_{m≤T−1} (λ−mq)p_m. The last term of B_T is zero. By (1),

    S_T = [V(T+1,q)−V(T,q)] / [16q r^(T−2)] = r A_T − B_T,
    S_{T+1}−S_T = q (r p_T − A_T).

On compact scaled intervals S_T=D(λ)+O(q) and the second line divided
by q is D′(λ)+O(q). These follow from the uniform estimates above and
the Lipschitz property of p. At zero and the first few integers one must
be more careful. For T≥3 with λ<r the terms (r−λ+mq)p_m are nonnegative,
with strict gain from m=2. For q sufficiently small this covers λ≤1/2.
For λ≥2.4, p_T vanishes and S_T decreases. The compact ranges [1/2,2.24]
and [2.25,2.4] have strict signs + and − by the certificate. On [2.24,2.25]
the second line is strictly negative, uniformly after division by q.
These facts give one sign change with at most one intervening zero, apart
from the initial ties V(1,q)=V(2,q)=V(3,q)=0. At a maximizing T, use the
opposite weak signs at T−1 and T and Lipschitz continuity to obtain
|D(λ)|=O(q). The strict slope gives |λ−λ*|=O(q) as claimed. This argument
is asymptotic. It makes no unimodality claim for arbitrary finite q.

## Finite computation

For q=1/b, put d=b−1. At step m the [integer recurrence](pivotgain_finite.py)
keeps, for every ramp i reached so far and j=0,…,i,

    H_{ij}(m) = 4 d^m Σ_{l<m} C(m−1−l,j) g_i(l).

Pascal's identity updates the j-th entry by adding the preceding one and
multiplying by d, using 4 d^m g_i(m) in place of the preceding entry for
j=0. A new ramp is initialized to zeros as all earlier inputs were zero.
The diagonal sum Σ_i H_{ii}(m)/d^(i+1) is 4 d^m times the convolution
in ODDSWIRE. Every division is exact. This gives d^m E_m without a tree.
Starting with C=B=0, first set C←dC+(−d^m E_m)₊, then B←dB+C.
At horizon m+2 the gain equals 4B/b^(m+2). Stop introducing positive terms
when the certified number of negative blocks has ended. Stop comparing
gains after a strict decrease in the analytic tail.

| b | Last m in first block | Second block | T maximizing gain | Gain, rounded |
|---:|---:|---:|---:|---:|
| 4 | 2 | — | 6 and 7 | 0.052734 |
| 13 | 9 | 19–22 | 19 | 0.087393 |
| 20 | 14 | 25–40 | 33 | 0.094791 |
| 50 | 38 | 59–110 | 105 | 0.112237 |
| 100 | 78 | 115–226 | 218 | 0.119974 |
| 400 | 317 | 453–923 | 892 | 0.126227 |
| 1,000 | 795 | 1,129–2,317 | 2,239 | 0.127516 |
| 4,096 | 3,263 | 4,617–9,507 | 9,187 | 0.128170 |

[All 35 inputs](metrics/pairwire_pivotgain_chances_001.csv) include the
last horizon checked, floors at 12 places and SHA-256 of the exact maximum
with numerator and denominator in lower-case hexadecimal separated by "/".
At b=4, only m=2 contributes. The gain is proportional to (T−3)(3/4)^(T−2)
for T≥4. This gives the adjacent tie independently.

## Replay

Use Python 3.13 with assertions enabled from the source directory.

```
python -I -B pivotgain.py
python -I -B pivotgain.py --reverse
python -I -B pivotgain_finite.py
python -I -B pivotgain_finite.py --reverse
python -I -B test_pivotgain.py
```

The rational proof ran in 0.981 and 0.841 seconds on a local CPU. The
finite sweeps took 5.954 and 5.973 seconds after postponing fraction reduction
until the maximum was final. The same table was first checked with fraction
reduction on every new record (124.758 and 120.603 seconds). Seven tests
include direct dynamic-programming comparisons and a floating-point check
by 8,192 midpoint cells at each of six inputs. No new training or paid work.
