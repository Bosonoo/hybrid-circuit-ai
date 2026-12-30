# TILTSCALE | Event mass controls the reverse comparison on finite products

[Protocol and checks](TILTSCALE.md) · [Earlier binary argument](TILTSIZE_PROOF.md) · [Earlier product argument retaining every minimum mass](TILTMASS_PROOF.md)

Write log for natural logarithms throughout. All probabilities are original probabilities until explicitly reweighted.

## 1. A theorem in terms of mass

Let S be a sum of real functions of independent variables on finite alphabets. Delete null letters and deterministic variables. At each site list letters in descending score order, breaking ties arbitrarily. Choose Q > 1 so each letter has conditional probability at least 1/Q given that the letter belongs to its suffix, including itself. In particular, one may take Q to be the inverse of the smallest positive letter probability over all sites. For uniform q-symbol sites take Q=q.

For the nonempty event F given by S ≥ t or S > t, write p = P(F). Set

    T = Q−1,                d = log(1/p)/log Q,
    Z = E exp(b(S−t)),      W = E [1_F exp(b(S−t))],        v = p/W.

**Theorem.** For all b ≥ 0,

    Z/W ≤ (1+T v)^d.                                                  (1)

Consequently C = inf over b ≥ 0 of Z satisfies

    C/p ≤ B_Q(d) = min_{0<v≤1} (1+T v)^d / v
                 = Q^d                                if d ≤ 1+1/T,
                   T d (d/(d−1))^(d−1)                if d ≥ 1+1/T.    (2)

On n uniform q-symbol sites, the best multiplier for events with at least q^(n−j) outcomes is B_q(j), for every integer j from 0 through n. When d > 1+1/T and Q=q on such a uniform product, equality in (2) requires a set obtained by fixing some coordinates to single letters and leaving all others free. Every nearest outside neighbor must have score t, and the event must exclude that level. These conditions also suffice. No claim of sharp interpolation at noninteger d is needed.

The arguments for prescribing v and for passing to the excluded-level limit are the same as in the binary result. More precisely if some score exceeds t, W grows continuously from p to infinity. Divide (1) by v and minimize. The derivative of the logarithm of the objective in (2) has sign (d−1)Tv−1. If the maximum equals t and p>0, the cut is closed and C/p=1 by taking b to infinity. For an excluded level continuity follows by restricting the infimum in a right neighborhood to a compact interval, using any score strictly above t.

The proof uses two entropy calculations. The first relates the desired inequality on a product to two smaller product problems. The second controls the loss in this step for arbitrarily large Q. In particular, simply discarding all Jensen slack from the first calculation is insufficient in general.

## 2. Splitting off the highest letter

We induct on the number of excess letters, meaning the sum of site sizes minus the number of sites. When none remain the event is certain. A full event or b=0 gives equality in (1). At v=1 every passing weight equals one and all outside weights are at most one, giving (1). We may assume 0<v<1.

For d≤1, Z≤W+1−p implies Z/W≤1+v(Q^d−1). Convexity in d of log(1−v+v Q^d) bounds this last logarithm by d log(1+Tv), proving (1). Thus assume d>1.

Choose one site. Call its highest letter branch 0 with original mass 1−r and all remaining letters branch 1 of mass r. The lower branch still satisfies the same suffix condition, and r/(1−r) ≤ T. Let h be the conditional probability of branch 1 given F. Each lower section in the remaining coordinates is contained in the top section, so h ≤ r. Write Wᵢ, Zᵢ for the **joint** contributions of the two branches, and

    s = W₁/W,        θ = Z₁/Z,          c = (r−h)/(1−r).

Nesting also holds under exponential reweighting of the remaining coordinates. Thus s≤θ. The lower weights at a fixed remainder are constant multiples of the top weight, one multiplier at most one for each lower letter. Let q be the average of these multipliers conditional on branch 1. Then Z₁/Z₀=qr/(1−r). For a random lower letter and a random remainder, the chance that the top letter passes and this lower letter fails is

    p ((1−h)/(1−r) − h/r) = p(r−h)/(r(1−r)).

On this difference, the top weight is at least one and the lower weight at most one. On the common passing section, the top weight is at least the lower and its corresponding multiple is exactly the lower. Averaging gives

    W₀/(1−r) − W₁/r ≥ p(r−h)/(r(1−r)),
    q r W₀/(1−r) − W₁ ≤ p c.

Together with W₁≥ph these imply

    v h ≤ s ≤ r−(r−h)v,        s ≤ θ ≤ (s+v c)/(1+v c).                (3)

The binary divergence D(s||θ) is nondecreasing in θ for θ≥s. Evaluating it at this upper endpoint yields

    D(s||θ) ≤ R(c) = log(1+vc) − s log(1+vc/s),                        (4)

where the term with s is zero for s=0. Writing s₀=1−s, s₁=s gives the chain identity

    log(Z/W) = D(s||θ)+ ∑ᵢ sᵢ log(Zᵢ/Wᵢ),                               (5)

omitting any empty section. This is just the result of expanding both sides.

## 3. Reducing to a scalar estimate

Write L=log(1+T), z=log(1+c), and f(t)=log(1+Tt). The upper section has original probability p(1+c), hence dimension parameter d₀=d−z/L. If h=0 only that section occurs in (5), with parameter v unchanged. By induction, the right side of (5) is at most log(1+vc)+d₀ f(v). This is at most d f(v) by convexity of log(1−v+v exp(z)) on 0≤z≤L.

For h>0 put

    u = c/h,          Δ = log(1+u),        d₁ = d₀+Δ/L,
    x = v h/s,        y = v(1−h)/(1−s).

Then d₁ is the parameter of the lower section since (1+u)/(1+c) = r/h. The tilt parameters in the two branches are x and y with 0<x,y≤1. Let

    K = f(v)−s f(x)−(1−s)f(y) ≥ 0.

This is the concavity inequality for f with v=s x+(1−s)y. Use induction separately in (5). After multiplying by L the slack between d f(v) and the resulting upper estimate is at least

    (d L−z)K + z f(v) − s Δ f(x) − L R(c).                             (6)

When c=0 the comparison follows at once. Assume c>0. For any a≥0 define

    J(a,t) = log(1+a) log(1+Tt)/L − log(1+a t).

Then (6) equals (d L−z)K + L[J(c,v)−s J(u,x)]. The following elementary identity follows by integrating the logarithms, canceling the lower square and exchanging dummy variables in one of the two rectangles:

    J(a,t) = a T (T−a)/L ∫_{0≤i≤t≤j≤1}
        (j−i) / [(1+Ti)(1+ai)(1+Tj)(1+aj)] di dj.                    (7)

In particular J(c,v)>0 since c<T. If u≥T then J(u,x)≤0 and (6) is strictly positive. If u<T and s≤h then x≥v. Formula (7) shows that J(a,t)/(at) decreases strictly with a and t in 0<a<T, 0<t<1. For the second variable substitute i=t w, 0≤w≤1, to see the integrand decrease and the remaining interval shrink. Since u>c and s u x=c v this again proves strict positivity, also when x=1.

It remains to treat 0<h<s, c>0 and u<T. Here we use the fact that d≥1 and keep at least (L−z)K of the first term in (6).

## 4. Vary the alphabet parameter with the split held fixed

Keep the numerical tuple h,s,c,v fixed. Vary L from Δ to its desired value, writing T=exp(L)−1 along this path. Set

    H(L) = (L−z)K + z f(v) − s Δ f(x) − L R(c).

These are scalar functions. It is unnecessary that a product law realize the intervening values of L. At L=Δ the argument using u=T shows H>0. We show that H cannot decrease. With

    A(t) = (1+T)t/(1+Tt),        A = A(v),        m = (s+T v h)/(1+T v),

the derivative of f(t) in L is A(t), concave in t. Thus K′≥0. Direct substitution gives

    K = D(s||m),            s A(x)=s A h/m.
    H′(L) ≥ G(c) = D(s||m) + A log(1+c) − (s A h/m) log(1+c/h) − R(c).   (8)

We prove G(c) ≥ 0. In this step vary c while keeping T,h,s,v fixed. Inequality (3) gives

    r ≥ r₀ = (s−vh)/(1−v),        c ≥ c₀ = (r₀−h)/(1−r₀).

We have 0<h<s<r₀<1. For c₀≤c≤Th differentiate the right side of (8) in c, grouping each term with its counterpart from R. This yields

    G′(c) = v [ (1−v)(T−c) / ((1+Tv)(1+c)(1+vc))
             − s(s−vh)(Th−c) / ((s+Tvh)(h+c)(s+vc)) ].

The ratio of the second term to the first in the bracket is

    [(Th−c)/(T−c)] [(1+Tv)/(s+Tvh)]
          · [(s−vh)/(1−v)] [(1+c)/(h+c)] · [s(1+vc)/(s+vc)].

The first two factors have product at most one because they are bounded respectively by h and 1/h. The next two have product at most one by r₀≤(h+c)/(1+c). The final one is at most one because s≤1. Consequently G(c)≥G(c₀).

## 5. An affine interpolation with two endpoints

Denote r₀ by R in this paragraph only. We now have

    s = R−v(R−h),        m = R−A(R−h),       h < m ≤ s < R,
    (s+vc₀)/(1+vc₀) = R.

In particular R(c₀) in the earlier notation is D(s||R). Also z₀ = log((1−h)/(1−R)) = log(1+c₀) and Δ₀ = log(R/h)+z₀ = log(1+c₀/h). The expression for G(c₀) is the following affine function of a formal argument w, evaluated at w=s:

    P(w) = w log(R/m) + (1−w) log((1−R)/(1−m)) + A z₀ − w A h Δ₀/m.

Here R,m,h,A are fixed when w is varied. The endpoints need not correspond to new split probabilities.

At w=m we get P(m) = A D(h||R)−D(m||R) ≥ 0 by convexity of binary divergence in its first argument, since m=(1−A)R+A h.

For w=R put a=(R−h)/R, b=(R−h)/(1−R)=c₀. Then

    P(R) = R [−log(1−A a)+ A(1−a) log(1−a)/(1−A a)]
          − (1−R) log(1+A b) + A(1−R h/m) log(1+b).

The bracket is nonnegative by convexity of t log t between 1−a and 1. The same convexity between 1 and 1+b gives

    log(1+A b) ≤ A(1+b) log(1+b)/(1+A b).

The remaining terms are therefore nonnegative as well, since

    (1−R h/m)/(1−R) = 1+(1−A)b/(1−A a)
                     ≥ 1+(1−A)b ≥ (1+b)/(1+A b).

This proves P(s)≥0. It follows from (8) that H is nondecreasing. Since it started positive, (6) is strictly positive here. This completes the induction proving (1).

## 6. Sharp and near-sharp regimes

The multiplier in (2) increases strictly in d. Fix j sites on a uniform q-symbol product. Give a chosen letter at each of these sites score zero, all its alternatives score −1, and ignore other sites. Above the excluded level −1 the probability is q^(−j) and the ratio to minimize is (1+(q−1)v)^j/v with v=exp(−b). This realizes (2) at every integer j as stated, including the full event. In particular the binary result is recovered without the separate change of variables in the earlier proof.

For the equality characterization, prescribe the interior minimizing v=1/(T(d−1)) when d>1+1/T. The case in which every passing score equals t has already been excluded. A site with multiple occupied letters but not identical sections for all letters can be used for the first split. Nesting gives 0<h<r, so (6) was strictly positive. If no such site exists, every site is fixed or free with identical sections. The event is then a face. At a free site the Jensen term K is strictly positive unless the two branches have equal v parameters. The top weight would exceed the average lower weight for every passing remainder if any lower letter had smaller score. Thus all scores at a free site must agree.

Remove the free sites and let the excess of the sole remaining passing tuple be g>0. All single-letter deviations have loss at least g. Comparing their factors to 1+(q−1)exp(−bg) gives strict inequality at the interior optimum if even one loss exceeds g. Therefore all immediate outside neighbors score t, which requires an excluded level. Conversely if every such neighbor has score t then all free-site scores agree and all single deviations have the same loss. This gives precisely the sharp example above.

## 7. Depth and the role of Q

Encode each letter as a unit coordinate vector in a separate block. On this support every linear functional is an additive score. Use the same Q for every ordering, for instance the inverse of the minimum single-letter probability. Let α be the mass of a least closed halfspace through a target y in the hull and I its Cramér transform. With d=log(1/α)/log Q, the infimum over directions gives

    α ≤ exp(−I) ≤ α B_Q(d).

The left inequality is the usual exponential estimate. The right follows using the direction realizing the least mass. Define g(d)=d log Q−log B_Q(d), zero up to 1+1/T and thereafter increasing to infinity with derivative log(Q(d−1)/d). Inverting on the latter interval gives d≤g^(-1)(I) and a bound exp(−I)/α ≤ B_Q(g^(-1)(I)). As I grows this upper factor is asymptotic to e T I/log Q.

For integer Q=q this leading coefficient is sharp. On j uniform q-symbol sites take the single-word construction above and center the cut at −1+ε with 0<ε<1 and j≥1+1/T. Tilt until the expected score equals this threshold. The tilt exists by the mean at zero and the limiting top score. The tilted vector mean y has depth q^(−j) because the cut isolates one vertex. Centering at y makes the full exponential mean stationary in the vector parameter, hence minimal by convexity. Thus letting ε decrease to zero realizes B_q(j) as a limiting factor. Then let j increase. The same argument uses an arbitrary real Q>1 for this one direction, but a direction-independent depth guarantee requires the suffix hypothesis throughout.

The bounds at a common Q use neither the full list of minimum masses nor a fixed number of sites. When those masses differ, the separate bound using every minimum may still be better. Independence remains essential to the split. No analogous dependence solely on d is claimed for an arbitrary dependent law.
