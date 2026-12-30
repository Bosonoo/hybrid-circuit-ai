# ODDSWIRE. Exactly when does the second pivot have two windows?

An extension of [SECONDWIRE](SECONDWIRE.md). This is the public-choice problem
inside the causal coefficient for local rankings under random transpositions.
It is an exact stopping calculation. It says nothing by itself about whether
a fitted network can learn the optimal schedule.

## Claim

Suppose flags are independent with common execution probability q in (0,1).
The second execution has just happened. Let m be the number of remaining
calendar dates, including dates on which nothing will execute. We compare
the two pivot choices with optimal subsequent play. Put

    D_m = J2(m) − J1(m).

Consider **strict** preference for pivot 2. Count maximal consecutive
nonempty blocks of integers m≥0 with D_m<0. The counts are for the whole
half-line. A particular finite experiment sees only 0≤m≤T−2.

| Probability | Blocks | First integer if nonempty |
|---|---:|---:|
| 0 < q < q₀ | 2 | 2 |
| q₀ ≤ q < 1−1/√2 | 1 | 2 |
| 1−1/√2 ≤ q < 1 | 0 | — |

The number q₀ lies strictly between 0.08094197828257 and 0.08094197828258.
Its odds are the unique root in [0.088,0.089] of the degree-20
[polynomial](metrics/pairwire_odds_coeff_001.csv) below. There is a tie at m=20
for q=q₀. For q=1, J1 is zero and J2 is four when m≥1 because the
third execution incurs a fixed cost. At m=0 both are zero. With q=0 the
decision never arises. For example at q=1/20 the two blocks are 2–14
and 25–40. The three changes after the initial ties are 2→1→2→1.
Within either branch the later low choice still has the monotone rule
proved in the earlier studies.

As q decreases to zero, multiply the last integer of the first block,
the first of the second and the last of the second by q. Their respective
limits lie in the following open intervals.

| Bound below | Bound above |
|---:|---:|
| 0.79726898781350 | 0.79726898781351 |
| 1.12660678767592 | 1.12660678767593 |
| 2.32234559736402 | 2.32234559736403 |

## Why at most two

Write r=1−q, w=q/r and a=1+w. Set

    z_l = a^l − 5/4 − 3wl/4,
    g_i(l) = min(1, max(0, z_l − i)),
    S_m = w Σ_{l=0}^{m−1} Σ_{i=0}^{m−l−1} C(m−l−1,i) w^i g_i(l).

Use C(b,i)=0 for i outside 0,…,b. The difference between f(i+3,l)
and f(i+2,l) in SECONDWIRE is 16 r^l g_i(l). Also
f(2,m)=4r^m(1+min(4 z_m,0)). Multiplying the difference in costs by
a^m/4 removes all the powers of r from the binomial expectation and gives

    E_m = a^m D_m/4 = a^m − 2 − min(4 z_m,0) − 4 S_m.             (1)

For m=0, D_m=0. At m=1 it vanishes for w≤1 and is positive otherwise.
Since z_l increases by w(a^l−3/4)>0, while z_m≤0 we have S_m=0 and
E_m=−3(a^m−1−mw), strictly negative for m≥2.

For all m with z_m≥0 apply Pascal's identity to (1). The new term with
l=m is w g₀(m), and the added trials shift the old index by one. Hence

    E_{m+1} − a E_m = 4w B_m,
    B_m = 1/2 − g₀(m)
          + w Σ_{l<m} Σ_i C(m−l−1,i) w^i [g_i(l)−g_{i+1}(l)].    (2)

In particular D_{m+1}−D_m has the sign of B_m. If both z_m and z_{m+1}
are in [0,1], only the index i=0 in (2) can contribute, and

    B_{m+1}−B_m = −w(a^m−3/4) + w z_m = −w(1/2+3mw/4).

Once z_m≥1, the isolated term is constant and every summand in the
double sum is nonnegative with nondecreasing binomial coefficient.
Thus B first decreases and then increases, allowing weak inequalities
and just one unrestricted step at the change. That step belongs on the
decreasing or increasing side according to its sign. D on the clipped
part can rise, fall, then rise. There can be an initial negative stretch
and at most one more dip. If the first clipped value is already positive,
the earlier negative stretch still leaves room for only the one dip.
The argument counts zeros as breaks in strict preference. The tail is
strictly positive by [the permanent cutoff proof](SECONDWIRE.md).
It also follows from (1) in probability units by dominated convergence
of the weighted binomial tail. In fact D_m tends to 4.

## The larger probabilities

For w≥1, g₀(1)≤(w−1)/4, and all g_i lie between 0 and 1. Retaining
the l=1 estimate and bounding l≥2 by a geometric sum gives, for m≥2,

    D_m ≥ 4−8r^m−16qr g₀(1)−16(r²−r^m)
        ≥ 12r(1−2r)+8r^m > 0.

For w<1, S₂=0. Formula (1) and the pre-clipping calculation give D₂<0
precisely when (1+w)²<2. This proves the stated onset at the larger
boundary once the possibility of a later second dip has been checked.

## The finite rational certificate

All interval endpoints in the [partition](metrics/pairwire_odds_boxes_001.csv)
are odds with denominator 10⁹. The 1,026 closed intervals cover [0.01,1]
with no gaps. The calculations on each apply to every real number in the
interval. No uniform grid approximation to the signs is involved.

On a cell [b,c] each z_l and S_m is nondecreasing in the odds.
Write H_m(w)=(1+w)^m−2. For m≥2 a sufficient test for positivity is
z_m(b)≥0 and H_m(b)>4 S_m(c). A sufficient test for negativity is
z_m(c)<0 or H_m(c)<4 S_m(b). In the latter test a point with z_m<0
is handled by its own formula.

* On 466 cells covering [0.01,0.088], the columns first and second are
  witnesses i,j with 2<i<j and D_i>0>D_j. Also D₂<0. This gives both
  blocks. The proof uses only the certified signs of the chosen indices.
* On 151 cells covering [0.088,0.089] and 409 covering [0.089,1], the
  bit at position m−3 of first, m from 3 to 22, records a proof of
  D_{m−1}<0 when set. Otherwise D_m>0 is checked. The only exception
  is m=20 on the middle cells, handled separately. These implications
  prevent a new negative block from starting after m=2 except possibly
  at this exception. All cells separately give D₂₂>0, z₂₂≥1 and B₂₂>0,
  so (2) controls the entire tail. For the last test use w=b in the powers
  and replace each square bracket by the positive part of g_i(l,b)
  minus g_{i+1}(l,c), taking the positive part after subtraction.
* On the middle interval D₁₁>0 and D₂<0. No ramp boundary occurs in
  the terms for E₂₀, as is checked by testing both endpoints. Expanding
  (1) gives the coefficients in increasing powers in the public table.
  In particular the constant is −1 and the last three are 42,12,1.
  The derivative is >5/2 on the whole interval. To reproduce this, divide
  into 64 equal subintervals. Bound each positive derivative monomial at
  the left endpoint and each negative one at the right. The polynomial
  changes sign between the odds of the two printed bounds for q₀.
  This identifies both the threshold and the treatment of its tie.

The [second calculation](oddswire_audit.py) checks each printed leaf
without generating the partition, recovers 4 S_m from the older conditional
cost code in probability units, sums all slope terms, verifies the polynomial
at 21 distinct odds and uses 128 derivative subintervals. The degree bound
is 20 since each factor w^{i+1} multiplies a polynomial of degree at most l
with i+l+1≤20. Both calculations use exact integer or rational arithmetic.

## Small odds, including an arbitrarily rare execution

Let x=mw, Z(u)=exp(u)−5/4−3u/4 and G_i(u) be the clipping of Z(u)−i
to [0,1]. Write

    I(x) = Σ_{i≥0} ∫₀ˣ G_i(u) (x−u)^i/i! du.

The sum is finite on every compact interval. For 0<w≤1/100 take
i=ceil(0.95/w) and j=ceil(1.6/w). Both z_i,z_j are positive. Use
log(1+w)≥w−w²/2 and exp(−v)≥1−v to see that

    exp(x)(1−x/200) ≤ a^m ≤ exp(x)

there and at intervening dates. For the upper bound on S_m integrate
on [lw,(l+1)w]. For every u on this interval z_l≤Z(u) and
w^t C(m−l−1,t)≤(x−u)^t/t!. Hence S_m≤I(x). In particular

    E_i/4 ≥ [exp(0.95)(1−0.95/200)−2]/4 − I(0.96) > 0.0065.

For a lower bound replace Z by
Z⁻(u)=exp(u)(1−u/200)−5/4−3u/4 and use the corresponding clipped G⁻.
This function before clipping is increasing on [0,1.61]. For index t
put d_t=1.60−(t+1)/100. Integrate over [(l−1)w,lw] intersected with
[0,d_t], l=1,…,m−1, for the negative witness. Then z_l≥Z⁻(u) and
each of the t factors in t! w^t C(m−l−1,t) is at least d_t−u
where the latter is positive, since (m−l−t)w≥x−u−(t+1)w.
Such cells cover the required interval since (m−1)w≥d_t.
This gives

    E_j/4 ≤ [exp(1.61)−2]/4 − Σ_{t=0}^4 ∫₀^{d_t} G⁻_t(u)(d_t−u)^t/t! du
          < −0.015.

For an upper bound on I(0.96) the same five indices suffice since
Z(0.96)<5. For the lower bound discarding other terms can only help.
[Exact bounds](metrics/pairwire_odds_bounds_001.csv) use cells of width
1/1000. The clipped factor increases, the power decreases. Use their separate
suprema for an upper sum and infima for a lower one. For exp(t), sum through
order 44 and add the term of order 45 divided by 1−t/46 for an upper
bound. Round the two bounds out to multiples of 10^(−35). This proves the
remaining range of odds. In particular very rare executions cannot destroy
the second block through integer rounding.

## The three limiting crossings

For w→0 with mw=x in a bounded interval, the same rectangles, or direct
Riemann convergence, give S_m=I(x)+o(1) uniformly. Indeed the clipped
functions converge uniformly at the grid points, the binomial powers
are falling products of a bounded number of factors within O(w) of
x−lw, and only a bounded set of indices contributes. Uniform continuity
then suffices. Define

    F(x) = (exp(x)−2)/4 − min(Z(x),0) − I(x).

Then D_m=16 exp(−x) F(x)+o(1). Before Z=0 and for x>0, F is negative,
being −3(exp(x)−1−x)/4. After Z≥0 the sign of the derivative of
exp(−x) F(x) is the sign of

    1/2 − G₀(x) + Σ_{i≥0} ∫₀ˣ (G_i−G_{i+1})(u) (x−u)^i/i! du.

Call this last expression B(x). Up to Z=1 we have B′(x)=−1/2−3x/4.
After Z=1, B(x) strictly increases since all integrands are nonnegative
and a term with i=1 has positive mass for x beyond the first saturation.
The three certified sign changes therefore give all positive roots.
Taking points strictly to either side of each crossing and using the
two-block result proves convergence of the three discrete endpoints.
Multiplication by q in place of w changes no limit, since q/w→1.

To verify each [root interval](metrics/pairwire_odds_roots_001.csv)
write u_i for the unique solution of Z(u_i)=i. Integrate each ramp
by parts. Its contribution with h=i+1 is the difference, between
u_i and min(x,u_{i+1}) when x>u_i, of

    exp(u) Σ_{t=0}^h (x−u)^t/t! + (3/4)(x−u)^{h+1}/(h+1)!.

This primitive increases on the interval since its derivative is
(exp(u)−3/4)(x−u)^h/h!. Use bisection for u_i, taking the endpoints
of the resulting intervals in the outward directions. Up to 2.4
no i≥8 contributes. The [limit calculation](oddswire_limit.py) uses
the exponential bound above for every comparison, taking 67 bisections
for each ramp endpoint before checking strict signs of F at the printed
rational bounds. Printed bounds suffice for verification. No floating
point is needed to locate these crossings.

## Endpoint correction

The first version of this note incorrectly said that both branches tie at
q=1 for every m. Knowing the final exchange eliminates the stopping loss
but does not eliminate the second pivot's fixed four for m≥1. The corrected
endpoint agrees with both the conditional sums and the Bellman recursion.
It changes no interval, table, optimum, or result for 0<q<1.

## Replay

From this directory with Python 3.13 and assertions enabled, run

```
python -I -B oddswire_check.py
python -I -B oddswire_check.py --reverse
python -I -B oddswire_audit.py
python -I -B oddswire_audit.py --reverse
python -I -B test_oddswire.py
```

The [sign table](metrics/pairwire_odds_sample_001.csv) encodes m=0,…,22
after an initial letter m, with "=" for a tie. This small numerical
panel illustrates the theorem. Its 2,392 comparisons and the 337 earlier
policy entries were all checked against (1). The interval reader used
12,211 distinct probability-domain values including interpolation points
per traversal. On the local CPU the two generator traversals took 6.086
and 6.106 seconds, the separate reader 3.971 and 3.735 seconds. Nine unit
tests include the Bellman recursion, the finite difference and a second
rectangular quadrature. All scripts use the standard library and do no
training. No additional billed cost.
