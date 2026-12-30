# TILTPAIR | A sharp second constant on uniform products

Follow-up to [TILTMASS](TILTMASS_PROOF.md), with [tests fixed separately](TILTPAIR.md). Use the same additive score and product measure, but we keep the actual reference projection masses rather than bounding each of them by a worst possible value. Write F for a nonempty upper cut, p its probability and C the optimized exponential upper bound. For one-sided limits take the event strictly above the level and the numerator centered at that level, as before. For a nonnegative list u let

    G(u,v) = ∏(1+uᵢv),     B(u) = min G(u,v)/v over 0<v≤1.

## 1. A bound using the reference projections

Put Qᵢ=μ_{−i}(projection of F without letter i), uᵢ=Qᵢ/p−1≥0. Then

    C/p ≤ B(u).

Fix 0<v≤1 and put a=1/G(u,v). If p≥a, the inequality with G(u,v)/v follows from C≤1. Otherwise a<1 because a nontrivial cut has an occupied fiber with a missing tuple. This follows by taking a one-site path from a member to a nonmember. Tilt to give F probability a and let Z be the exponential mean at that parameter. The tilted law is a product. For its projection masses Pᵢ the projection inequality gives ∏(Pᵢ/a)≥1/a. Outside F the likelihood multiplier is at most 1/Z. Thus

    (Pᵢ−a)/a ≤ (Qᵢ−p)/(aZ) = uᵢ p/(aZ).

Hence G(u,p/(aZ))≥G(u,v), giving p/(aZ)≥v by strict increase. This proves the bound by optimizing v. For one site the projection is the unique empty tuple with probability one, so the same argument holds.

For any rectangular F=∏Aᵢ, Qᵢ/p is the reciprocal of the mass of Aᵢ at its site. Assign score one inside Aᵢ and zero outside. At threshold k−1+ε, with ε positive and decreasing to zero, the ratio tends to B(u). Indeed after writing v=exp(−b) the objective is v^(ε−1)G(u,v), whose minimizer stays bounded away from zero. Thus the event-specific estimate is optimal on every box, including those with unrestricted sites. The whole space also has ratio one.

## 2. A loss from the least-probable atom

Use rᵢ,wᵢ,p₀ from TILTMASS. Let b be a tuple attaining the highest score, choosing any maximizing letter at each site. Every occupied fiber at i contains its letter bᵢ. Put

    δᵢ=1−rᵢ Qᵢ/p,
    sᵢ(v)=v/(rᵢ+(1−rᵢ)v),
    s(v)=min sᵢ(v).

For X from μ conditional on F, the expectation of (rᵢ/μᵢ(bᵢ)) 1_{Xᵢ=bᵢ} is rᵢ Qᵢ/p. Each such variable is in [0,1] and the product has expectation p₀/p. By the union bound in product form,

    ∑δᵢ ≥ 1−p₀/p.

The exact factorization and arithmetic-geometric mean inequality yield

    G(u,v)/G(w,v) = ∏(1−sᵢ(v)δᵢ) ≤ (1−s(v)(1−p₀/p)/k)^k.

This gives another proof of the penalty in TILTMASS. At v minimizing G(w,v)/v we even have a factor at most exp(−s(v)(1−p₀/p)), with s(v)≥v. It uses the maximizing tuple of the additive score. The dual total correlation proof in TILTMASS separately estimates the projection losses under the tilted law.

## 3. At least two qualifying tuples

Let k≥2. Fix j with largest rⱼ and replace wⱼ by 1/(2rⱼ)−1, leaving the other entries unchanged. Call the list w'. Then

    G(w',v)/G(w,v)=1−s(v)/2.

**Claim.** If |F|≥2 then C/p≤B(w'). If |F|≥3 the inequality is strict. When there are two equally least likely letters at j the bound is best possible among events of size at least two.

If |F|=2, the two tuples differ in exactly one position i. Indeed replacing any letter of the other tuple by the maximizing one preserves qualification. If they differed in two positions, there would be a third tuple. Therefore F is a box and δᵢ≥1/2, proving the claim by the product formula.

If |F|≥3, we have p≥3p₀. Evaluate the last bound in §2 at the minimizing argument for w'. Write s=s(v), so 0<s≤1. We claim

    (1−2s/(3k))^k < 1−s/2.

For k=2,3, expand the polynomial. The quadratic coefficient is respectively 1/9 and 4/27, both below 1/6, and any cubic term is negative. For k≥4 the logarithmic derivative of G(w',v) with respect to v on the log scale is at most one at this minimizer, including the possibility v=1. All k−1 unchanged terms (1−rᵢ)sᵢ are at least s/2. Therefore s≤2/(k−1)≤2/3. Now

    (1−2s/(3k))^k ≤ exp(−2s/3) ≤ 1−2s/3+2s²/9 < 1−s/2.

This proves strictness.

Finally take two least likely letters at j and a single least likely letter at every other site. Their rectangular product has the required list w'. Section 1 proves sharpness. For fair binary sites this makes a whole coordinate immaterial, yielding the unrestricted sharp factor for k−1 bits, including k−1=1. In a nonuniform product the tie hypothesis is sufficient. We do not assert it is necessary or give an optimal restricted factor for every reference law.
