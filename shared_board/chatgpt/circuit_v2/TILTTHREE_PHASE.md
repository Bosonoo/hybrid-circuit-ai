# TILTTHREE | Where is a third choice optimal?

Secondary analysis following the first [three-family](TILTTHREE_PROOF.md) pass. No change to the fixed grids. The results below follow from Theorem 2 there. They concern the two fractional parts of base-two logarithms, without a sampling assumption. The area computed below is an area in the unit square, not an estimate of the fraction of real-world cases.

## A two-dimensional formula

Suppose d=n−floor(log₂ M) tends to infinity and M≥d². Set

    t={log₂ M},       u={log₂(M/d)},      z=2u−t,
    A=log₂(4/e),      B=log₂(27/(2e²)),  S=B−A,
    D(z)=min({z},(1−{z})/2).

Here {x}=x−floor(x). Then

    −log₂[U/(e d M)] = f(t,u)+o(1),
    f(t,u)=min(t, A+min(u,1−u), B+D(z)).

Indeed, as the number of fair coordinates varies, log₂ v(2,b) moves by integer steps, with fractional part u. The best penalty is the distance to an integer. Similarly log₂ v(3,b) has fractional part {2u−t}, with a loss at half rate on the negative side, by the square root in the formula. Both bracketing values are available since M≥d². The error is uniform and logs are safe since the normalized face value is at least 1/2. The last two terms compare candidates with v of constant order. A degenerate candidate can also reproduce the face.

## Region and area

The third term is strictly smallest precisely when

    t > B,
    max(B−t/2, S/2+t/4) < u < min(t−B/2, (1+t−S)/3).                          (1)

To see necessity, it must have t>B and S<u<1−S. In that range −0.38<z<0.51 and D(z)<1−B<0.131 at a win. Thus z≥1/3 cannot win, and D(z)=max(z,−z/2) at every win. Requiring both of these linear terms to be strictly smaller than each of t−B, u−S and 1−u−S yields (1). The remaining two inequalities are automatic since S<B/2 and 1−S>1/2. Conversely (1) gives the same six strict inequalities, and D(z)≤max(z,−z/2) since zero is always one of the possible integer shifts. This proves the equivalence.

Put X=2(A+B)/3 and Y=(2+2A+B)/4. The lower endpoint changes formula at X and the upper at Y, with B<X<Y<1. For t in [B,1], the section length in (1) is

    3(t−B)/2 − 3(t−X)_+/4 − 2(t−Y)_+/3,

where the subscript + means positive part. The expression is nonnegative since each of its three slopes is positive. The area of strict third-family preference is consequently

    3(1−B)²/4 − 3(1−X)²/8 − (1−Y)²/3 = 0.0118749485089994... .                  (2)

A strict limiting advantage persists for the finite comparison on any compact subset of the interior. No finite winner is asserted on a boundary.

## Worst leading value

In the same regime the sharp uniform lower limit of U/(e d M) is

    2^(−Y) = e/864^(1/4) = 0.5013788920342594... .

Indeed if f(t,u)>Y then t>Y and Y−A<u<1+A−Y. Consequently z<2+2A−3Y=Y−B and −z/2<1/2+A−Y<Y−B. This makes the third term strictly smaller than Y, a contradiction. Equality is reached at t=Y and u=1+A−Y, where all three agree. To approach this point with integers take d nearest to 2^(j+B/2) and M nearest to 2^(3j+Y). Then t→Y and u→Y−B/2=1+A−Y. The choice n=d+floor(log₂ M) gives the desired lengths.

One can likewise approach any interior point of the square, replacing B/2 by the fractional part of the desired difference t−u and Y by the desired t, with a one-sided adjustment at a wrap if necessary. The restriction M≥d² is relevant. For instance at M=2^j−1 and d=2^(2j) the normalized limit is 1/2, since neither v(2,b) nor v(3,b) can be kept bounded away from zero.

## Why 2/3 costs can matter even as d grows

This refinement was derived after registration of the binary experiment. It is independent of the grid counts. For integer j tending to infinity take

    a=floor(√2 · 2^j)−2,    z=floor(a/32),   M=1+a+C(a,2)+z,
    d=nearest integer to (21/20)√2 · 2^j,   n=d+floor(log₂ M).

Then M/4^j→1 from below, since the deficit from rounding the target for a down by at least two dominates a/2+1+z in the expression for M. We have r=2j−1 eventually and d−a is asymptotic to a/20, so family 3 at b=0 uses exactly these a and z. The limiting scores after division by e d M are

* Face, 1/2.
* Best family 2, C₂ · (21/20)/√2. Indeed the two bracketing dyadic arguments v(2,b) straddle one at b=j and b=j−1, and the larger value here corresponds to b=j−1.
* Family 3 at b=0, C₃ · 20/21, strictly larger than both. For b≥1 the argument halves or more and cannot compete. The boundary estimates in Section 6.4 of the binary proof cover degenerating arguments in both families.

Replacing those z costs of 2/3 by one therefore gives a genuine loss. All other constructions with the same omission can only fall in value. The change in log optimum is asymptotic to 9/(32a). To verify the constant, both the original optimal y=exp(−t/3) and the one after omission are asymptotic to 3/a. At any common y the log objective difference equals z log((1+y²)/(1+y³)). Evaluating this difference at the two minimizers brackets the difference of the minima. Both endpoints are asymptotic to 9/(32a). Thus this distinction is invisible in the leading formula.

## Reproducibility

Run `python -I -B tiltphase.py` from the V2 directory. The [rational checker](tiltphase.py) uses an atanh series for the logarithms and an exponential series for e, with explicit positive tail bounds. It encloses (2) and the fourth power of the worst coefficient. It also compares (1) with direct evaluation of all three competitors on 65,536 pairs of midpoints using bounds on A and B. This extra grid is exploratory. Its discrete hit rate is not the analytic area.
