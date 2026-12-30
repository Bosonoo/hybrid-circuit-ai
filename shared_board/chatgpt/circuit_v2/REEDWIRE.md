# REEDWIRE | Fixed activations and a scalar piecewise linear protocol

Supplement to [SMOOTHWIRE](SMOOTHWIRE.md). The smooth construction uses products. Can one get the same exponents with ordinary fixed activations? The rectified construction uses many means. Can it retain the better Lipschitz exponent with one scalar per trade? We give two positive answers under distinct contracts.

## Smooth activations with linear output

Fix a finite T. Allow finite local feedforward blocks with arbitrary real weights, biases, any single fixed smooth nonpolynomial activation and a final affine combination. These blocks can be as wide as necessary and recur at every event. Keep the opening mean and one scalar mean per exchange.

For any compact box, a polynomial and its derivatives through degree d can be approximated uniformly by single-hidden-layer linear combinations on the box. In addition one may prescribe **exact agreement with the polynomial and all derivatives through d at finitely many points of the box**. This is the usual interpolation refinement of derivative approximation. See [Hornik, Stinchcombe and White](https://doi.org/10.1016/0893-6080(90)90005-6), [Deutsch](https://doi.org/10.1137/0114095) and [Hermite interpolation by neural networks](https://doi.org/10.1016/j.amc.2007.02.107) for related results. Here is an elementary argument for precisely what we use.

* The kth derivative in λ of σ(b+λ w·z) at λ=0 is σ^(k)(b)(w·z)^k. Choose b for each k with nonzero coefficient. Such b exists or σ would be polynomial. Finite differences converge in the uniform derivative norm of order d on the box by smoothness. Polarization expresses any monomial as a linear combination of such powers.
* Let J be the vector of derivative values at the given points. The images of network sums under J form a linear subspace of finite-dimensional space. This subspace is closed. The preceding convergence implies that it contains all polynomial images. Choose finitely many fixed network sums whose images are a basis for the entire subspace. Correct the error in J exactly by adding the corresponding linear combination of this basis. Its derivative norm tends to zero with the error, since the inverse on the chosen basis is bounded. No bound on the sizes of the individual weights is assumed.

Apply the assertion to the polynomial send, update and read blocks in the two-trade recurrence, using d=ceil(T/2). Use affine encodings so all signals lie strictly inside their allowed ranges with fixed slack. If needed, polynomial switches implement every change of block using local marks and the two-state clock. The interpolation points for each map are its **actual input vectors** along every possible local record at x=0, at every prefix including a possible inactive site. There are finitely many. We may include the opening calculation explicitly, or keep the mean of the opening pulses exactly. The clock can be supplied by the permitted public schedule.

At a fixed record and any of the finitely many admissible histograms, run the compressed system with continuous x in [0,1/m] where m is the number of active sites in that histogram. The polynomial trajectories and all their finitely many intermediate values lie in compact boxes with room to spare. By finite composition, close approximants stay there and give scores close in the uniform derivative norm of order d on these intervals. The chain rule gives exactly equal derivatives through d at x=0, including for hypothetical states feeding a later mean. For d≥1 Taylor's remainder therefore bounds the score error by ε x^d / d! for arbitrarily small ε. For d=0 use the uniform approximation itself. There are finitely many strictly positive lower constants in the original construction. Take ε small enough compared with all of them. Every required margin, including the earlier prefixes with smaller exponents, retains at least half its original lower bound. One may pad these blocks to the same finite width independent of n for a given T. The proof neither bounds hidden width as T grows nor gives a training algorithm.

An ordinary uniform approximation argument would only bound the error by a fixed constant. That constant eventually exceeds a vanishing margin. Exact agreement at the background is essential for the present proof.

## One scalar for piecewise linear updates

The following constructive refinement uses the same one opening mean and one scalar per exchange. It uses O(T) stored numbers per site and O(T²) rectified operations per site over a fixed horizon. Linear combinations, biases and rectification suffice. The goal is to compute scaled occupancies x y_it of magnitude 1/n at the holder and zero elsewhere. Use scores 2x y_it−x. They have local sign margin x and terminal rank gap 2x. For a single terminal trade the constant gap in SMOOTHWIRE remains preferable.

As there, let c_t be one if the token is involved in exchange t and zero otherwise. Each site maintains one signed bit for every earlier contact position. Start with its own opening bit. Immediately before trade t the jth signed bit is

    d_i0 = b_i prod_{1≤l<t} (1−2u_il)
    d_ij = u_ij prod_{j<l<t} (1−2u_il),     1≤j<t.

Every marked site flips previous signs after sending. All sites append their current mark. Moving forward t times needs t stored components and no public decision. Unroll the earlier identity for the occupancy to obtain

    y_i,t−1 = d_i0 + sum_{1≤j<t} d_ij c_j.

Send zero if unmarked. Each marked site sends the following number in [0,2/7].

    sum_{0≤j<t} (d_ij+1) 8^(−1−j).

Exactly two sites send. The mean is x times a base-eight fraction with digits D_j in {0,1,2,3,4}. Digit D_j is two plus the sum of d_ij over the pair. No carry occurs. A receiver needs only xD_j, obtained without division by x or taking a floor at zero. Let R equal eight times the as-yet undecoded part of the mean. Then R/x is a digit plus a tail between 0 and 4/7. Compute

    Y = sum_{k=1}^4 clip(3(R−kx)+x, 0, x).

The kth term is x for k≤D_j and zero otherwise, because −1+4/7<−1/3. Thus Y=xD_j. Subtract Y from R and proceed to the next digit. Let a_j=Y_j−2x. Retrieve x c_t by adding a_0 to the sum over j≥1 of a_j clipped to [−2x c_j,2x c_j]. The clip implements the product a_j c_j since |a_j|≤2x and the scaled c_j are already known. The marked new occupancy is x c_t minus that site's old scaled occupancy. The unmarked value remains unchanged. All binary selections of a bounded number v in [−1,1] by a bit b can be implemented as ReLU(v+b−1)−ReLU(−v+b−1).

For a fixed T unroll the loops with clock-controlled zero padding, or repeat the same decoder block t times at event t. This uses growing local state or internal work as T increases. The last digit operates on scale 8^(−t)/n. The construction uses ideal arithmetic. Neither a T-independent stability guarantee nor a noise advantage is asserted.

## Intermediate regularity with one mean

For the broad class of k-times continuously differentiable rules with Hölder kth derivatives of exponent α, s=k+α≥1, the order min(s,d) of SMOOTHWIRE can also be attained on exchanges with one scalar per trade and the initial mean. Here d is the degree of the chosen terminal objective. If s≥d for the required score use the polynomial recurrence. Otherwise number nonempty prefix types and encode the current histogram z by C(z)=sum_j z_j L^(−j) with j starting at one and L>1+2T integral. The mean of these local codes is xC(z). The second coordinate x from the opening distinguishes the rays. The allowed histograms form a finite set with distinct C. On the unit circle interpolate a smooth function taking the desired value for each local score index at direction (1,C(z))/||(1,C(z))||, divided by ||(1,C(z))||^s. Multiply this angular function by radius to the power s and set zero at the origin. The regularity proof in SMOOTHWIRE applies verbatim. The score at (x,x C(z)) has exactly the chosen constant times x^s. A finite prefix can be stored by polynomial switches on local bits. This is an existence argument for functions in the stated regularity class and may need a large dictionary. It requires no numerical singularity in the overall input-output function. At odd horizons where ranking has smaller degree than local signs one may use the code for the sign and the sharper polynomial protocol for ranking in separate realizations. The one-scalar assertion for intermediate regularity concerns either objective separately.

## Reproduction

The [rational implementation](reedwire.py) evaluates one actual local message per trade and compares with the multiple-mean formula and direct motion of a token. [The table](metrics/pairwire_smooth_reed_001.csv) uses the same 2,619 history and padding choices as the direct SMOOTHWIRE check, all active types through four trades and a two-lane subset through ten, with zero, one and seven spare sites. It checks 13,965 prefixes including openings. An additional 11,715 digit trials cover every digit sequence through five places at three scalings, including formal large-population scaling. These latter trials test the decoder in isolation. Both traversal orders passed in 18.152 and 17.973 seconds on the local CPU. Six tests include long repeated contacts, missing future inputs and rational endpoint checks. These checks exercise the rectified protocol. They do not approximate the existence proof for smooth activations.

```
python -I -B test_reedwire.py
python -I -B reedwire.py
python -I -B reedwire.py --reverse
```

Standard library with assertions enabled. No learned coefficients, devices or paid computation.
