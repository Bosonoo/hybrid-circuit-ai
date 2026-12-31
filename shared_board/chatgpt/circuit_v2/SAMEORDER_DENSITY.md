# SAMEORDER | When one success matrix serves all four corners

[General result and conventions](SAMEORDER_PROOF.md) · [Finite checks](sameorder_density.py) · [Plan for the trained cases](SAMEORDER.md)

31 December 2026 UTC. The following is a mathematical comparison with a more symmetric choice of sources. The sparse assignments of the actual experiment are different. No new neural outcomes enter these calculations and they change no prediction.

## From explanations to rectangles of ones

Take two distinct ordered choices x₀,x₁ from d values and, independently, two distinct ordered choices y₀,y₁ from e values. Assume d,e ≥ 2. Use **one** binary matrix H with d rows and e columns for the paired successes on all four corners. On corner (i,j) the required answer still depends on whether i = j. H(xᵢ,yⱼ) only says whether both opposed decisions succeed. It need not itself predict an answer. There are h = (d−1)(e−1) completions of each specified pair at a given corner and N = deh assignments. Put m = number of ones and Q = number of all-one two-by-two submatrices, with unordered rows and columns.

Then the number of successes lost by requiring a shared additive explanation, beyond what an explanation fitted separately to each assignment must lose, is exactly

~~~text
S − L = mh − 4Q.
~~~

Indeed, for each one of H there is a directed four-cycle of weight h on the four groups, with x repeated in the row groups and y in the column groups. Its arcs are distinct from those used by the other ones. The cycle forces cost at least h although no one legal assignment realizes it. The cyclic cut loses exactly h per one. This proves S = mh. Each all-one submatrix gives four complete assignments, so L = 4Q. The identity separates the cost of fitting one explanation to the same local pairs in different contexts from the cost on just one context.

Thus at fixed m, maximizing this gap in this restricted case is exactly a problem of minimizing the number of four-cycles in a bipartite graph. Counting common neighbors, integer convexity and four-cycle supersaturation are established techniques. See [Nagy, European Journal of Combinatorics 75 (2019), 19–31](https://doi.org/10.1016/j.ejc.2018.07.015), particularly the [proof of Theorem 2.1 and Lemma 2.2](https://arxiv.org/pdf/1711.09282#page=5). We make no claim to a new general four-cycle bound.

## One side of fixed size

Let D(d,e) be the maximum of (S−L)/(4N) over binary H. For 0 ≤ α ≤ d, put k = floor(α) and

~~~text
b(α) = [k(k−1) + 2k(α−k)] / [d(d−1)],
J(d) = (1/4) max over α of [α/d − b(α)²].
~~~

The continuous piecewise linear function b joins its values on consecutive integers. For all e ≥ 2,

~~~text
J(d) ≤ D(d,e) ≤ J(d) + 1/[16(e−1)].
~~~

**Upper bound.** Use α = m/e. Sum the size of the intersection of each two distinct rows over unordered row pairs. Each column of weight t contributes t(t−1)/2. This sum is least when column weights differ by at most one, by transferring one from any weight at least two larger than another. Thus the average of r/e over row pairs is at least b(α), where r counts the common ones in a given pair. With p = r/e,

~~~text
L/N = average of r(r−1) / [e(e−1)]
    = average of p² − p(1−p)/(e−1)
    ≥ b(α)² − 1/[4(e−1)].
~~~

Use the nonnegative variance of p and p(1−p) ≤ 1/4. Since S/N = α/d, this gives the upper bound. A finite integer refinement used in the code sets (k,f) = divmod(m,e), P = d(d−1)/2, and (v,w) = divmod(e k(k−1)/2 + fk,P). Then Q ≥ P v(v−1)/2 + wv by the same balancing argument on the row intersections. These choices need not all be attainable together.

**Lower bound.** For any α, draw every column independently. Give it k ones with probability 1−(α−k) and k+1 otherwise, spread uniformly over subsets of the chosen size. At α = d use only size d. A given row is selected with probability α/d and a given pair with probability b(α). Two distinct columns are independent. Thus the expected values of S/N and L/N are α/d and b(α)² respectively. Some deterministic matrix attains at least the expected difference. Maximize over α to conclude. This is an existence argument for matrices of indicators, with no assertion about their realizability by a particular neural family.

Hence the limit as e grows with d fixed is J(d). Compute it exactly interval by interval. On [0,1] the objective grows. On [k,k+1] for k ≥ 1 the maximum occurs at b(α) = (d−1)/(4k) if attainable, or at the nearer end of the b interval. Keep the best over k.

| d | Maximizing α | b | J(d) |
|---:|---:|---:|---:|
| 2 | 5/4 | 1/4 | 9/64 |
| 3 | 2 | 1/3 | 5/36 |
| 4 | 21/8 | 3/8 | 33/256 |
| 5 | 28/9 | 1/3 | 23/180 |
| 6 | 4 | 2/5 | 19/150 |

### Exact finite answer with two rows

An empty column can gain a single one without increasing Q. No maximizer has an empty column. Let t columns have weight two. Then m = e+t and Q = t(t−1)/2. Hence the maximum of S−L is the maximum of (e+t)(e−1) − 2t(t−1). Take all nearest integers to (e+1)/4. Each such t gives exactly binomial(e,t) times 2 raised to e−t maximizing matrices. For example there are twelve at e = 3. This agrees with the limiting value 9/64 after dividing by 4N. The equality case d=e=2 in the more general bound has value 3/16.

## When both sides grow

A direct four-cycle estimate gives a second limit. Put p=m/(de). Draw the two rows and two columns independently **with** replacement for this intermediate calculation. Conditional on the rows, success on both at one column has probability R. The probability all four hit is the mean of R², at least the square of the mean of R. The latter mean is itself the mean squared column density, at least p². Hence this probability is at least p⁴. The probability of a row or column collision is ρ = 1−(1−1/d)(1−1/e). Conditioning on no collision gives L/N, so L/N ≥ p⁴−ρ.

On the other hand, an independent Bernoulli(p) matrix has expected S/N = p and expected L/N = p⁴ since the four entries in each legal assignment are different. Maximize (p−p⁴)/4 at p = 4 raised to −1/3. We obtain

~~~text
3 / (16 ∛4)  ≤  D(d,e)  ≤  3 / (16 ∛4) + ρ/4.
~~~

The limit when both d and e grow is therefore approximately 0.11812 of all paired opportunities. This differs from a bound uniform in the sizes or a limit taken with one side fixed.

## Small complete checks

The program counts all-one submatrices by intersections and by testing the required four bits. It checks the collision inequality for each matrix, the expected numerator under independent random bits by grouping by m, and the two-row result. For up to nine bits it constructs every directed cycle used for the lower bound, checks the attaining order, and enumerates the legal assignments again. It also tests the integer upper bound on each matrix, checks the asymptotic formulas in rational arithmetic at selected sizes, and compares transposes. Forward and reverse traversals reproduced this table.

| d | e | Assignments | Matrices | Largest S−L | Attaining matrices | D(d,e) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 4 | 16 | 3 | 4 | 3/16 |
| 2 | 3 | 12 | 64 | 8 | 12 | 1/6 |
| 2 | 4 | 24 | 256 | 15 | 32 | 5/32 |
| 3 | 3 | 36 | 512 | 24 | 6 | 1/6 |
| 3 | 4 | 72 | 4,096 | 44 | 36 | 11/72 |
| 4 | 4 | 144 | 65,536 | 84 | 24 | 7/48 |

~~~text
python -I -B -S sameorder_density.py
python -I -B -S sameorder_density.py --reverse
~~~
