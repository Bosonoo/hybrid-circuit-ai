# ALLRIVAL | Sharp gains when no word can help

Analysis of the model in [ALLRIVAL](ALLRIVAL.md). Use the price characterization and completion argument in [GAPCURVE](GAPCURVE.md). A bank is required to have initial margin at least μ, with 0<μ≤1. Throughout, L≥2 and every word differs from the target at every position. All letters have at least one rival. The allowed number of incoming words is positive.

## 1. Main result

Let n be the number of rows, K an upper budget for the number of distinct incoming words, S=min(n,L,K) and N=min(n,K). Assume at least two rivals per position. For L≥4 the largest value of g(t,u)=t/(1+t)−u/(1+u) is

    g(T, V)    with    T=max(1/2, (Sμ+S−1)/(2S−1)),    V=T−(1−T)(1−1/S).

This includes the value zero at S=1. The formula also holds at L=2,3 when min(n,K)≤L, and for every L≥2 when the alphabet is limited to exactly two rivals at each position. With a single rival per position there is only one possible interfering word and the gain is zero.

For L≥4 and μ≤1/(2S), this gives 1/3−1/(2S+1), approaching 1/3 with increasing S and decreasing μ. Permitting words to preserve target letters raises the corresponding supremum to 1/2 already with two linked positions. Compare [GAPCURVE](GAPCURVE.md). All optima here vary the old categorical bank freely. We use no arbitrary linear decoding and no learned policy.

### Smaller lengths

If at least three rivals at every site are available and N=min(n,K)>L, use the same T,V unless one of these cases applies. Only floors μ<1/(2L) need a modification.

* L=2, N=3. Let z be the smaller positive solution of z+1/z=1+√5. Use T=max(z,√μ), V=T².
* L=2, N≥4. Take T=max(1/3,μ+1/4), V=T−1/4.
* L=3, N≥6 and μ<(√793−27)/16. Use T=max(1/3,(6μ+2)/7), V=(7T−2)/6.

For L=3, N=4,5 the primary formula still applies. Both the row budget and the dictionary budget enter the proof through support size.

## 2. A projection with at most N positive entries

Write h for the position-wise harm vectors, one unit per position. For each h, take a point d(h) in the bank's convex hull with d(h)≥t h. The coordinate maximum H is one on all observed rivals and zero elsewhere. The precommitted reciprocal price u is the largest v for which one convex combination dominates v H. Necessarily u≥μ.

We need a probability distribution p on the observed rivals with at most N positive entries such that p·d(h)≤u for every h. There are two arguments. If n≤K take an extreme optimal static multiplier x≥0 in the original program, Dᵀx≤1. Its support has size at most n. Discard all unobserved coordinates. This cannot increase x·d(h) because d(h)≥0. The remaining entries sum to x·H=1/u. Normalize.

If K<n, instead keep just the covering points d(h) as a restricted bank. On observed coordinates every constraint is covered somewhere to level t. Other coordinates are automatically nonnegative on this restricted bank. Its precommitted level is positive and no larger than u, because the points are mixtures from the original bank. Take and normalize an extreme multiplier for this smaller problem on observed coordinates only. There are at most K row inequalities. The positive optimum for the restricted bank is guaranteed by averaging all its covering points. This supplies the desired p.

In particular u≥t/N. The largest entry of p is at least 1/N and some word hits that coordinate. This already proves zero gain when N=1.

## 3. Averaging the largest rival in each position

Fix the distribution p. At each position j choose a word hitting a rival with locally maximal weight. Choose between these L words with probabilities yⱼ, adding weights if the same word occurs more than once. A position with zero total weight may nominate any word. The expected projected score on the corresponding d(h) is at most u.

Write q=(1−t)/t. Every covered word requires target probability at least t in **every** position of its covering point. Consider a subset of s rivals at one position. Each shortfall below t is at most t, and their sum at that position is at most 1−t. An incoming hit permits no shortfall at its own rival.

Order each position's positive weights nonincreasingly and decompose them into uniform initial segments. The segment of length s has mass s times the difference between entries s and s+1, with zero at the end. All segment masses together sum to one. Each segment contains a chosen maximum. Its expected mean advantage divided by t is at least

    B(s,y) = 1 − [(1−y) min(q,s) + y min(q,s−1)] / s,

where y=yⱼ. This follows by bounding the shortfalls, using the guaranteed hit when this position is nominated. Other hits can only strengthen the bound. Thus u/t is at least the smallest B(s,y) over segments present. Positions and segments need not be independent.

For t≥1/2 choose uniformly over nonempty positions, of which there are at most S. On singleton segments B(1,y)=1−q+qy≥1−q+q/S. For s≥2, B(s,y)=1−q/s≥1−q+q/S since S≥2. Hence

    u ≥ max(μ, t−(1−t)(1−1/S)).

Above the margin floor the sloping term has slope greater than one. Since u≤t, g decreases on that branch, and on the floor it increases. This yields the advertised high-level optimizer T.

For t≤1/2 and N≤L, u≥t/N=t/S. The gain using max(μ,t/S) increases weakly through 1/2. If there are exactly two rivals per position and N>L, use uniform y=1/L on all positions. Singleton segments give B≥1/L, while segments of length two have an incoming hit for every word and mean score at least t/2. This proves the same lower bound. In all remaining cases μ≥1/(2L) directly excludes a larger gain below 1/2 by monotonicity on the floor.

## 4. The range through t=1/3

We now take N>L, so S=L. Call Hₛ=1/(s+2)−1/(Ls(s+1)+1). For t≤1/3 the best gain cannot exceed the gain at t=1/3 with u=max(μ,1/(3 min(N,2L))). To see this, if N≤2L use u≥t/N. If N>2L and μ≥1/(6L), use the floor alone. Otherwise the proposed upper bound is H₂. The construction in Section 6 attains it.

Set y=1/L. A uniform initial segment of size s gives the following lower bounds on u, in the sense that one takes the least over s.

    t/(Ls)                            for t≤1/(s+1)
    (1−1/L+1/s)t − (1−1/L)/s         for 1/(s+1)≤t≤1/s
    (1+1/s)t − 1/s                   for t≥1/s.

These follow directly from B. For s=1,2 and t≤1/3 the gain is at most H₂. For s≥3 the left branch gives at most Hₛ. The right branch decreases in gain starting at t=1/s where its bound is 1/s²≥1/[L(s−1)s], giving gain at most Hₛ₋₁. The sequence Hₛ decreases for integers s≥2. Indeed the decrement of the second reciprocal is less than 2/[Ls(s+1)(s+2)]≤1/[(s+2)(s+3)].

For the middle branch write v=At−B with A=1−1/L+1/s and B=(1−1/L)/s. The sign of the derivative of g(t,v) is the sign of

    [(1+v)/(1+t)]² − A,    where    (1+v)/(1+t) = A + (s−2L+1)/[sL(1+t)].

For s≤2L−1 that ratio is nondecreasing, so the maximum is at an endpoint. For s≥2L and s≥5, the gain is at most 1/(s+1)≤1/6<H₂. At L=2 and s=4 the ratio decreases from 41/48, whose square is less than A=3/4. Thus this branch never improves on its left endpoint either.

## 5. From one third to one half

Assume N>L, μ<1/(2L). Put a=q−1 in [0,1]. Values of B(s,y) are y at one, (1−a+ay)/2 at two, and at least (2−a)/3 above two. Uniform y=1/L therefore gives

    u ≥ min(t/L, [(3L−2)t−(L−1)]/(2L)).

The first branch increases in gain up to 1/2. The second has slope at least one so its gain decreases as t increases. Without a floor, the maximum is at 1/2 or 1/3. For L≥4 we have H₁≥H₂ since 12L²−40L+1≥0. Therefore t=1/2 wins even with the given floor.

At L=2 and N≥4 the sloping branch t−1/4 is active up to 1/2. Apply the floor, giving T=max(1/3,μ+1/4). At L=3 and N≥6, (7t−2)/6 is active up to 2/5. The maximum on that branch occurs at 1/3, the crossing with the floor, or the endpoint 2/5 when the floor covers the interval. The endpoint cannot improve on the gain at 1/2. At the floor crossing the gain is (2−μ)/[(9+6μ)(1+μ)]. It beats 4/21 just when 2−27μ−8μ²>0. This gives the cutoff in Section 1. Both statements use the matching constructions below.

### Constrained support

For L=2, N=3 at least one position has at most one positive weight. Give that position probability t of being nominated and the other 1−t. This gives u≥t² since (1−at)/2=t and (2−a)/3≥1/(2+a)=t. Differentiating g(t,t²) gives the sign of 1−2t−2t²−2t³+t⁴, decreasing from positive to negative. Division by t² gives (t+1/t)²−2(t+1/t)−4. The floor delays the optimum to √μ if this is larger than z.

For L=3 and N=4 or 5, one position again has at most one positive weight. Use nomination probability b=min(1/3,(2−a)/(4+a)) there, and (1−b)/2 at each other position. These probabilities give u≥tb. The part with b=1/3 cannot beat the gain at one half. The other part is v=t(4t−1)/(1+2t) up to t=2/5. Its derivative increases from 23/25 and [(1+v)/(1+t)]²≤(17/20)², so the gain decreases. Its highest value 3/16 is less than 4/21. Applying the floor cannot increase it.

## 6. Banks attaining the bounds

We specify rows by local target mass t and rival masses totaling at most 1−t. Distribute any leftover uniformly over the target and all rivals in that position. This leaves every signed advantage unchanged and produces ordinary probabilities. Any set of position marginals within a row is realizable by their product. A single read still uses the same row weights for every position. To increase the margin up to μ≤t, interpolate every row by the same fraction toward a row with every advantage equal to t. Duplicate rows when needed. Each row covers its own designated word to level t. Since no signed comparison exceeds t, the adaptive reciprocal price is exactly t. Interpolation toward a row with all advantages t raises the fixed level and initial margin by the same affine map whenever these are equal, as all observed comparisons receive the same offset and unobserved ones never obstruct the margin in these examples.

**High levels.** Choose S positions with one marked rival each. Make S words and S rows. Word i hits just mark i, using an auxiliary rival at every other position. In row i put mass 1−t on an auxiliary rival at position i, on the marked rival at other marked positions, and leave the residual mass at all unmarked positions for uniform allocation. For S=1 simply use all advantages equal to t. This works for t≥1/2. Uniformly mixing rows attains the stated level and uniformly projecting on the S marks limits it.

**One third.** With three rivals per position, place min(N,2L) marks, at most two at each position. Use one word and row per mark. Each word selects its mark and elsewhere an auxiliary unmarked rival. Put mass one third on each nonspecified mark in its row, zero on the word's mark and on each auxiliary rival. All unmarked advantages are one third. Uniform projections and uniform mixtures witness u=1/[3 min(N,2L)].

**Two marks per position.** For 1/3≤t≤1/2 and N≥2L distribute 2L marks as above. At the hit position put mass t on the other mark. At all other positions put (1−t)/2 on each mark. Nonmarked advantages are t. Uniform weights on rows and marks give u=[(3L−2)t−(L−1)]/(2L).

**Three marks at two positions.** Place two marks at the first position and one at the second. Make three words as above. On the first two rows, put mass t on each unselected mark in its own position. On the third row put mass (1−t)/2 on each of the first two marks. Every auxiliary comparison gives t. With marks ordered as specified, the signed advantages of the rows restricted to the marks are

    (t,         0,          0)
    (0,         t,          0)
    ((3t−1)/2,  (3t−1)/2,  t).

Use the read weights ((1−t)/2,(1−t)/2,t) on rows and the projection weights (t,t,1−2t) on marks. The read gives t(1−t)/2+t(3t−1)/2=t² at each of the first two marks and t² at the last. The projection gives t² for each of the first two rows and t(3t−1)+t(1−2t)=t² for the third. Thus the boundary and the small irrational maximizer follow from an explicit bank.

**Proof correction.** The first version of this paragraph assigned the projection weights to the read as well. They coincide only at t=1/3. At t=2/5 that choice gives 2/25 on the last mark instead of 4/25. The old probabilities, prices and maximizing argument are unchanged. The calculation of the prices used independent linear programs for the two directions. The revised [unit checks](test_allrival.py) multiply the displayed array on each side.

## 7. A sufficient test for a given dictionary

Keep a nonempty specific dictionary of size K, L≥4 and n≥K. Suppose S=min(L,K) marked comparisons exist at distinct positions, each hit by at least one word and no word hitting two. Store one row per word. For t≥1/2 at each marked position put mass 1−t on the marked rival if missed. If hit, put this mass on a different rival. At unmarked positions leave the residual for uniform allocation. For a single mark use all advantages t. Every row covers its own word. For S≥2 each auxiliary rival in a marked position can be charged on at most one of the S selected rows. Uniform weights on one row per mark therefore guarantee margin and static level at least t−(1−t)(1−1/S). A uniform projection over marks gives exactly that score for rows hitting one mark and at most that for all others. This attains the class bound at T. If only r<S marks can be used the same construction with r yields a lower bound.
