# TILTMASS | Nonuniform products and stability at the extreme

Proof of the [product prediction](TILTMASS.md). The reference law μ is any product of positive probabilities μᵢ on k finite alphabets of sizes at least two. A symbol of probability zero can be removed before starting. Ignore deterministic sites. We use natural logarithms. The comparison is for an **additive** score s and arbitrary real t. It applies directly to linear scores in concatenated site indicator coordinates.

## 1. Sharp constant

Let F={x : s(x)≥t}, p=μ(F), Z(b)=E exp(b(s−t)), C=inf Z(b) over b≥0, rᵢ=min μᵢ, wᵢ=1/rᵢ−1, p₀=∏rᵢ, H(v)=∏(1+wᵢv). Let z minimize H(v)/v on 0<v≤1 and put R=H(z)/z. The ratio C/p for p>0 has least upper bound R for these fixed marginals and arbitrary site scores. For k=1 the factor 1/p₀ is attained on a least likely symbol scored 1 against 0, at a positive t no larger than p₀. Assume k≥2 below. Then z is the unique positive solution of

    ∑ wᵢ z/(1+wᵢ z) = 1.

Indeed the left side increases strictly from zero to k, crosses one by v=1 since wᵢ≥1, and the derivative of log(H(v)/v) with respect to log v is the left side minus one. Only two uniform binary sites give z=1. We show the stronger inequality

    C/p ≤ R / (1+(z/k)(1−p₀/p)).                                      (1)

### Projection bound at a tilt

If 0<p<1/H(z), tilt by a finite b>0 to give F mass a=1/H(z). The reweighted law ν(x)=μ(x) exp(b(s(x)−t))/Z(b) is a product, and the desired b exists by continuity and concentration on maximizers. Write Qᵢ for the ν probability that deleting site i leaves a projection of F. For any x in F let fᵢ(x) be the μᵢ mass of the occupied fiber at the other letters, counting **all** completions in F. With ρ=μ conditioned on F and v=p/(aZ(b)), direct summation gives

    (Qᵢ−a)/a ≤ v E_ρ[1/fᵢ−1] ≤ v wᵢ.                               (2)

Indeed outside F the exponential in the numerator is at most one. Divide the outside reference mass of each occupied fiber by its inside reference mass to get 1/fᵢ−1.

Let λ be ν conditioned on F. Denote by K relative entropy and by Hₛ Shannon entropy. Set

    S = Hₛ(λ) − ∑ Hₛ(Xᵢ | X_{−i}),    X distributed as λ.

This is dual total correlation. For each i it bounds I(Xᵢ ; X_{−i}) from above by the entropy chain rule on the other coordinates conditioned on Xᵢ. In particular S≥0. Since ν is a product,

    ∑ K(λ_{−i},ν_{−i}) = (k−1) log(1/a) − S.

Each projected divergence is at least log(1/Qᵢ) by restricting to its support. Thus

    ∑ log(Qᵢ/a) ≥ log(1/a) + S.

This is a product projection estimate with its entropy slack retained. For related methods see [Ellis, Friedgut, Kindler and Yehudayoff](https://arxiv.org/abs/1510.00258) and [Austin](https://www.kybernetika.cz/content/2020/3/459/paper.pdf). With (2) it implies H(v)≥H(z), so v≥z and C≤Z(b)≤Rp. If p≥1/H(z) the basic bound instead follows from C≤1.

## 2. A quantitative penalty

Continue first with the balancing tilt, and write

    η=C/(pR),   L=log(H(z/η)/H(z)),   dᵢ=log((1+wᵢv)/(Qᵢ/a)).

As v≤z/η we have S + ∑dᵢ ≤ L. From (2),

    E_ρ[1−rᵢ/fᵢ] ≤ (rᵢ/v)(1+wᵢv)(1−exp(−dᵢ))
                   ≤ (1+1/z)dᵢ/2.                                (3)

The last step uses v≥z, rᵢ≤1/2 and z≤1. Write Mᵢ for the event that a fiber has at least two letters in F and m=|F|. On a fiber of size h, conditional on the other coordinates under ρ, the expectation of rᵢ/μᵢ(Xᵢ) is h rᵢ/fᵢ. Therefore

    ρ(Mᵢ)+E_ρ[1−rᵢ/μᵢ(Xᵢ)] ≤ 2 E_ρ[1−rᵢ/fᵢ].

For h≥2 use h≥2 on the left, for h=1 the first probability vanishes. Summing and using 1−∏uᵢ≤∑(1−uᵢ) on [0,1] proves

    ∑ρ(Mᵢ) + 1 − mp₀/p ≤ (1+1/z) ∑dᵢ.                               (4)

Here E_ρ[p₀/μ(X)]=mp₀/p exactly.

For the other part of the argument, draw X from λ and independently redraw just its i-th letter from its marginal λᵢ. The probability that this gives a point outside F is at most 1−exp(−I(Xᵢ ; X_{−i}))≤S, by the support inequality for K(λ,λᵢ × λ_{−i}). On singleton fibers this exit probability is exactly the probability of a changed letter. On F the density λ/ρ is at least v≥z. Thus for independent U from ρ and Y from λ,

    P(Uᵢ≠Yᵢ) ≤ ρ(Mᵢ) + S/z.

Sum over i. The chance of full agreement is at most the largest atom of ρ, itself at most 1−(m−1)p₀/p. Hence by (4),

    1−p₀/p ≤ k S/z + (1+1/z) ∑dᵢ ≤ kL/z.                            (5)

When p≥1/H(z) no balancing is required. In that case η≤z, so L≥log(H(1)/H(z)). Also L≥−log η because the logarithmic derivative of H is at least one past z. Then

    1−p₀/p ≤ log(p/p₀) = log(C/η)+log(z H(1)/H(z)) ≤ 2L ≤ kL/z.

Finally L=∑ log(1+qᵢ(1/η−1)), where qᵢ=wᵢ z/(1+wᵢ z) have sum one. Thus L≤1/η−1. This proves (1). In particular there is a uniform penalty if F contains two or more tuples. We do not claim this penalty is sharp.

## 3. Sharpness and equality

For k≥2 choose a least likely symbol at each site. Score one for each such match. At t=k−1+ε, 0<ε<1, only their tuple qualifies. Setting u=exp(−b) gives Z(b)/p=u^(ε−1) H(u). The minimizing u solves ∑wᵢu/(1+wᵢu)=1−ε. It tends to z as ε decreases to zero, giving R in the limit.

For any finite score spectrum the one-sided comparison at a threshold t uses F={s>t} and C evaluated at t. This is the ratio limit from higher thresholds. The numerator is continuous there because max s>t bounds minimizing b uniformly in a neighborhood. The preceding proof still applies since outside F we needed only s≤t. Equality in (1) at ratio R requires p=p₀. Hence F consists of one tuple of least probability. Unless z=1, p₀=1/H(1)<1/H(z). Equality of the basic bound forces v=z, then all inequalities (2) are equalities. Every one-site neighbor outside F must have s=t because b>0 and all probabilities are positive. Conversely equal gaps at that threshold give exactly the displayed construction after translation and rescaling. For z=1 there are two independent uniform bits. The next-best score is at least the mean of the four scores by additivity. To attain R=4 the threshold must be at most the mean since C=1, and hence the two one-letter deviations must both have the same score t. For closed events the required exclusions preclude attainment for k≥2.

## 4. Halfspaces

Use site indicators as the ambient coordinates and let y lie in their convex hull. Write α(y) for the least closed halfspace probability through y and I(y) for the Cramér transform of μ in nats. As in [TILTCUT](TILTCUT_PROOF.md), optimizing over score directions gives exp(−I(y))≥α(y). For k≥2, applying (1) to a direction attaining the minimum probability gives the reverse ratio bound with p=α(y). For k=1 use the basic bound.

For sharpness at k≥2 let y be the vector of marginals of the minimizing tilt from the one-tuple example. Its expected score is t because the optimum is interior. A halfspace through y contains just the one tuple of mass p₀, and any containing closed halfspace contains at least one atom. Thus α(y)=p₀. The full exponential mean centered at y has zero gradient at the given tilt, so by convexity its minimum over all directions equals C. The ratio tends to R. At k=1 use the reference mean and the cut above. No discretization of directions or genericity is needed.
