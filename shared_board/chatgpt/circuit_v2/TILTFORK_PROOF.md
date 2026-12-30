# TILTFORK | A sharp comparison conditional on at least two outcomes

This note supplies the argument proposed in [the study plan](TILTFORK.md). It solves the arbitrary-probability case left open by [the earlier bound](TILTPAIR_PROOF.md). The proof uses an elimination order and a separate argument at a crossing of two comparison curves. The score extrema in the later checks are independent of the proof.

## 1. Statement and order of optimization

Let μ be a product of k positive laws on finite alphabets. Discard one-letter alphabets and assume at least one remains. The score S is a sum of arbitrary real functions of the individual letters. Let F be the event S ≥ t, of mass p > 0. Write

    C = inf over b ≥ 0 of E exp(b(S−t)).

Also allow the one-sided comparison obtained by taking the event S > t and the same C. This is the limit at thresholds decreasing to t from above. The numerator converges since each fixed b gives an upper bound continuous at t and the limiting value is bounded below by each approximating infimum.

Write rᵢ for the least symbol probability at site i, and τᵢ for the sum of its two smallest symbol probabilities, including multiplicity. Put

    wᵢ = 1/rᵢ − 1,                  uᵢ = 1/τᵢ − 1,
    G(v) = ∏ᵢ (1+v wᵢ),             Qⱼ(v) = (G(v)/v) (1+v uⱼ)/(1+v wⱼ).

**Theorem.** For at least two passing tuples the best factor is

    C/p ≤ R₂ = maxⱼ min_{0<v≤1} Qⱼ(v).

The supremum for each event containing at least three tuples is strictly smaller. If there are such events, their collection is finite, so there is also a uniform positive gap for those events at fixed μ. The only events attaining or approaching R₂ consist of two tuples differing at one site j attaining the maximum. At j they use two symbols of total mass τⱼ. Elsewhere they use symbols of minimum mass. Every such event realizes the claimed value as a limit.

The order of the max and min matters. On site probabilities (1,1,98)/100 and (1,9)/10 we have

    Q₁(v) = 1/v + 58 + 441v,       Q₂(v) = 1/v + 99.

Both minima are 100. Yet the minimum of the larger curve is 4500/41 at v = 41/441. Bounding C/p by a common envelope of these curves would leave an error of almost ten percent.

## 2. A conditional calculation

Use the original probability μ and the product law ν obtained by tilting at b with density exp(b(S−t))/Z, where Z is the exponential mean. On F let ρ and λ be the conditional laws of μ and ν. Set

    a = ν(F),        W = E[1_F exp(b(S−t))],         v = p/W.

Then 0 < v ≤ 1, λ ≥ vρ on F, and ν ≤ avμ/p outside. Also Z/p = 1/(av). We may prescribe v anywhere in this interval. Indeed if some passing score exceeds t then W increases continuously from p to infinity. Otherwise lower the threshold enough to preserve F. That increases or preserves the numerator C and gives the required strict passing score. This also covers the event consisting of the whole sample space.

A site is active in an event when it takes at least two distinct letters there. Choose an active site i and any letter h with positive conditional mass. Fixing it gives a section Fₕ on the remaining sites with tilt probability aₕ. Denote the cylinder with this section and unrestricted letter at i by Dₕ. Its tilted probability is aₕ. The two likelihood inequalities give

    aₕ/a ≤ λ(Dₕ) + v(μ(Dₕ)/p − ρ(Dₕ))
          ≤ 1 − v + v μ(Dₕ)/p
          ≤ 1 + v Lₕ,
    Lₕ = max(0, μ(Dₕ)/p − 1).

The middle inequality used λ ≥ vρ on the part outside the cylinder but inside F. We have μ(Dₕ)/p = ρᵢ(h)/μᵢ(h), so Lₕ ≤ wᵢ. Here and below node probabilities and v refer to the current event on its remaining sites.

At least one h satisfies λᵢ(h) ≥ ρᵢ(h) > 0 by summation. In its section the conditional experiment has the same b with the site score subtracted from the threshold. Its new parameter vₕ satisfies

    vₕ = v ρᵢ(h)/λᵢ(h) ≤ v.

This identity follows by writing its two unnormalized section masses. It would not be justified for an arbitrary letter. It is the reason to retain all eligible sections in an upper estimate without committing to a specific one for every b.

For a one-tuple event on the remaining sites the reciprocal of a is at most the product of their factors 1+v wᵢ. To see this let x be that tuple. At each i, the sum of tilted probabilities of its one-letter alternatives divided by ν(x) is at most v(1/μᵢ(xᵢ)−1). By independence these are tilted marginal odds against the letters of x. Multiply one plus each such bound. The empty product is one.

## 3. A finite family of comparisons

Order sites by increasing rᵢ with any fixed tie rule. While the event has at least two members, choose its first active site in that order. Branch on every occupied letter. Record the factor 1+v Lₕ, remove the site and repeat with Fₕ. At a singleton put in the ordinary factors 1+v wᵢ for all remaining sites. No inactive site can become active later. Call the last removed site the terminal site of the path.

For each full path multiply its factors and divide by v, calling the resulting function P(v). The reciprocal estimate in Section 2, with induction on remaining sites, gives

    Z/p ≤ max over paths P(v).

Indeed, for a letter with vₕ ≤ v, apply induction to 1/aₕ using **products before division by v**. Each of those products is increasing or constant. Replace vₕ by v and multiply by the bound on aₕ/a. Only at the initial node do we divide by v. All paths have coefficients determined by the event and μ alone.

For a terminal site j choose a maximizing tuple on the other remaining sites. Its letters y belong to every nonempty section by additivity, so the terminal singleton is exactly y. Write γ for the conditional probability at that node that the other coordinates equal y. The allowed letters above y have total reference mass f ≥ τⱼ because j is active. Hence μ(Dₕ)/p = γ/f at termination and

    Lₕ = max(0,γ/f−1) ≤ uⱼ.

In particular P(v) ≤ Qⱼ(v) for a path terminating at j. If it visited any earlier active site this inequality is strict. Equality Lₕ = wᵢ at an earlier site would require ρᵢ(h) = 1.

For the proof of strictness assume from now on that |F| ≥ 3. A path terminating immediately at the root also has Lₕ < uⱼ unless uⱼ = 0. In fact equality with uⱼ > 0 would force γ = 1 and f = τⱼ, giving just two tuples. In the exceptional case uⱼ = 0 the alphabet is binary and γ < 1. The unclipped inequality at the root then gives the sharper factor 1−v(1−γ).

Take 0 < v₀ < 1/(2R₂). On [v₀,1] use the constant factor 1−v₀(1−γ) in that exceptional root case. This is sufficient and leaves positive products with nonnegative coefficients. For this modified family,

    P(v) < Qⱼ(v)   for all paths on [v₀,1].

Every path has value above R₂ at v₀ because even a discounted factor exceeds one half. The same is true for every Qⱼ at or below v₀. The adjustment is unnecessary for k = 1, but the argument also covers that case.

## 4. What a problematic crossing would require

Minimize the path envelope on [v₀,1]. Write v for a minimizer and E for the minimum. We will prove E < R₂. Every path is convex on the positive line because its Laurent polynomial uses nonnegative coefficients at powers −1, 0, 1, 2 and so on. Its composition with inversion is also convex. The same is true of every Qⱼ.

Suppose E ≥ R₂. At the minimizer of Qⱼ, which lies above v₀, every path ending at j is strictly below E by Section 3. Thus a path attaining E at v cannot have zero derivative there. A minimum of the envelope at v = 1 would have a maximizing path of nonpositive derivative, forcing that path to attain its own minimum there. This is impossible. A minimum at v₀ is likewise impossible since every path has a smaller value somewhere to its right. At an interior minimum of a finite maximum, the smallest and largest derivatives among maximizing paths straddle zero, by the two one-sided derivatives. Take maximizing paths P with positive derivative and T with negative derivative. Write j and i for their respective terminal sites.

At a minimizer of Qⱼ the path P is below P(v), so that minimizer is to the left of v. The minimizer of Qᵢ is to the right of v. Put

    Dₘ = v Qₘ′(v)/Qₘ(v),   η_P = 1−P(v)/Qⱼ(v),   η_T = 1−T(v)/Qᵢ(v).

A tangent at x = 1 to Qⱼ(vx)/Qⱼ(v) gives min Qⱼ / Qⱼ(v) > 1−Dⱼ because the minimizing x is positive and Dⱼ > 0. Similarly use Qᵢ(v/x)/Qᵢ(v) to obtain min Qᵢ / Qᵢ(v) > 1+Dᵢ. Both minima are at most R₂ ≤ E. Therefore

    Dⱼ − Dᵢ > η_P + η_T.                                         (1)

For each site m abbreviate

    yₘ = v wₘ/(1+v wₘ),    tₘ = v uₘ/(1+v uₘ),
    cₘ = 1 − (1+v uₘ)/(1+v wₘ),      sₘ = v/(rₘ+(1−rₘ)v).

Here 0 ≤ tₘ ≤ yₘ ≤ sₘ ≤ 1, 0 < cₘ < 1 and 1−tₘ = (1−yₘ)/(1−cₘ). The y's and s's are nonincreasing in the chosen site order. The derivatives and the equality of path values give

    Dⱼ−Dᵢ = cᵢ(1−tᵢ) − cⱼ(1−tⱼ),
    (1−η_P)(1−cⱼ) = (1−η_T)(1−cᵢ).                            (2)

If yⱼ ≤ yᵢ, the derivative difference is at most

    (1−yᵢ)(cᵢ−cⱼ) / ((1−cᵢ)(1−cⱼ)).

It is positive, so cᵢ > cⱼ. Since 1−yᵢ ≤ 1−cᵢ, the last bound is at most (cᵢ−cⱼ)/(1−cⱼ) ≤ η_P, contradicting (1). Thus yⱼ > yᵢ and j precedes i. Substituting cᵢ−cⱼ from the second line of (2) into the first and using (1) gives

    cⱼ(tⱼ−η_P) > (2−cᵢ)η_T + cᵢtᵢ.

In particular the two paths must satisfy both

    η_P + η_T < tⱼ,        η_T < cⱼ(tⱼ−η_P).                      (3)

## 5. Why the necessary losses are incompatible

The relative loss of a product of factors each reduced by a fraction between zero and one is at least the loss at any single factor. At a site m before termination, a path choosing h loses at least

    sₘ (1 − max(ρₘ(h),rₘ))

relative to the ordinary factor. Indeed 1+v Lₕ = 1−v+v max(1,ρₘ(h)/μₘ(h)). The ρ here is the conditional probability at that node.

If the two paths first differ at m before j, they use different letters of the same node. Both are still nonterminal there. If either displayed maximum uses rₘ, the corresponding path loses at least yₘ ≥ tⱼ. Otherwise the two letter probabilities sum to at most one and the two losses sum to at least sₘ ≥ tⱼ. Both contradict (3). Thus they reach the same node at j. Skipping sites inactive in an event cannot cause an earlier disagreement when the preceding choices coincide.

At j write γ and f as in Section 3. The terminal factor of P loses relative to 1+v uⱼ at least

    min(tⱼ, (1−γ) v / (τⱼ(1+v uⱼ))).

The first alternative corresponds to clipping at zero. A constant root discount can only increase this loss. As v / (τⱼ(1+v uⱼ)) lies in [tⱼ,1], it follows that tⱼ−η_P ≤ γ.

Path T continues at j. The reference probability of any section relative to p is no greater than that of the full projection. Compute the latter by summing over each occupied fiber with mass f_z. This gives

    μ(Dₕ)/p ≤ E_ρ[1/f_z] ≤ (1−γ)/rⱼ + γ/τⱼ.

Since the right side is at least one, the inequality survives the clipping used to define 1+Lₕ. Relative to the ordinary j factor, T loses at least γ cⱼ. Consequently η_T ≥ γ cⱼ ≥ cⱼ(tⱼ−η_P), contrary to (3). This proves the strict statement for at least three qualifying tuples.

## 6. Sharpness

Two qualifying tuples cannot differ in two sites. A tuple maximizing each site score qualifies, and replacing just one letter of another passing tuple by the corresponding maximizing letter cannot make it fail. Thus any two-tuple event is a rectangle. If its accepted site masses are bₘ, its sharp factor from [the rectangle argument](TILTPAIR_PROOF.md) is the minimum of ∏ₘ [1+v(1/bₘ−1)] / v. This is bounded by min Qⱼ at the varying site j, with strict loss if any accepted mass exceeds its required minimum. For strictness simply evaluate at the minimizer of Qⱼ. Conversely choose j maximizing min Qⱼ, and take two least letters there and a single least letter everywhere else. Score each site one for membership in that set and zero otherwise, with threshold tending to k−1 from above. This gives the stated optimum.

The proof establishes the second constant for a cardinality condition on the support. The analogous problem with a prescribed event probability or with a prescribed number greater than two is different.
