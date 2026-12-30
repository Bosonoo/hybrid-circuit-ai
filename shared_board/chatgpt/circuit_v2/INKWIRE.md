# INKWIRE | Does a high-order response require training?

30 December 2026 UTC. **After** the six development coefficient measurements in [PINWIRE](PINWIRE.md), **before** making these measurements on the initial weights or training the additional 24 students. This supplementary argument and new control keep the original study and prediction criteria intact. All data are synthetic.

## An analytical negative control

For each of the two actual local learners (slots and tied), with the real arithmetic interpretation in PINWIRE, the following assertion holds. For Lebesgue-almost every choice of real parameters, simultaneously at every finite order r≥1,

* the two destinations have a nonzero background difference B_r,
* the alternating coefficient C_r at the first permitted degree is nonzero,
* at sufficiently large n, exactly half of the 2^r required pairwise rankings are wrong. This is a statement about strict inequalities before scoring tolerance, not about full selections or a threshold uniform in r.

Thus a high-order response can coexist with failure to compute the corresponding decision. Nonvanishing is a weak criterion. Neither its sign nor a useful magnitude is assured by this result. The statement is about Lebesgue measure in the actual weight spaces, not the probabilities of fitted checkpoints or of binary floating point programs.

For fixed r, B_r and C_r are real analytic functions of the weights. At fixed finite time the common mean in the compressed dynamics is affine in x=1/n holding the current states fixed. The operations are compositions of real analytic functions, including the activity of an inactive site inserted with zero mass. Differentiation a finite number of times at x=0 preserves real analyticity in the parameters. It suffices to give one nonzero example for each function, by the [zero-set theorem](https://arxiv.org/abs/1512.07276) and countable subadditivity. Different examples can be used for different functions. The last bullet follows by continuity and the two parity classes.

## Bias witness

Ignore the common signal, use retention 1/2, and make the target higher at a marked site. A tanh applied to its mark followed by a positive output weight gives this contrast. For the electrical cell, set the inhibitory logit to a large negative constant, taking the limit to remove that term. The tied cell can ignore its signed recurrent input to the gates and proposal. The final two sites have identical earlier histories. One is marked on three lit samples of the penultimate trade, the other four ticks later. Their increments above a common baseline decay for different lengths of time. The second site wins strictly. Continuity also gives nonzero bias at finite weights.

## A witness at every order

This construction is an existence proof. No scores made by this circuit are substituted for experimental outcomes. Let u_i be the current illuminated mark, o the illuminated opening pulse common to all, and d_i the local illuminated identity pulse of the initial holder. On blanks these are all zero. Each is an actual input. Use this family of real parameter settings indexed by L and an opening amplitude e.

1. Let the update fraction be sigmoid(L (o+u_i)), tending to one on opening or marking and exactly 1/2 otherwise. This can be implemented using two hidden units tanh(o) and tanh(u_i), rescaled by 1/tanh(1). Use the negative logit for GRU retention.
2. With m the pre-tick mean, put

       z_L(m,u) = [tanh(m−1/2 + L(1−u)) + tanh(m−1/2 − L(1−u))]/2,
       w_i = z_L(m,u_i) + e tanh(d_i)/tanh(1).

   This uses three more hidden units. On marked ticks z_L equals tanh(m−1/2). On other ticks it tends to zero, with all derivatives in m on compact intervals. There are sixteen available units. Unused coefficients can be zero.
3. In the electrical cell use drive 4 w_i and inhibitory logit −L. In the tied cell ignore recurrent candidate weights and use pre-activation 2 w_i for the candidate. The map from the signed candidate to the unit interval yields (1+tanh(2 w_i))/2 = sigmoid(4 w_i). In the limit both families realize the same update.

At e=0 in this limit the entire state of the sites equals 1/2 from the first tick on. Opening and trade marks never coincide. Differentiate with respect to e at zero. Just after the third opening sample the sensitivity is one at the starting site and zero elsewhere. Subsequently it is multiplied by 1/2 on unmarked samples and becomes the mean of all previous sensitivities on marked samples. The sensitivity of the hypothetical inactive site stays zero. This uses the derivative of sigmoid(4w) at w=0, equal to one. Factor out 1/2 at every step after that third opening sample. In the resulting variables unmarked values stay fixed and on a trade both marked sites take q times the sum of all distinguished values, q=2x. This happens on each of the three lit samples.

Consider one layer of two exchanges. Let S be the entering sum. The two source values in exchange order are E and L' and the two fresh destinations have zero sensitivity. Define H=q+2q² and A=H+4q³. After three pulses the first destination has value t=A S−H E. The next destination gets A(S−E+2t)−H L'. Their difference changes when the source order is exchanged. Taking half the difference between the two orders eliminates the coefficient of S and gives

    f(x)(E−L'),  f(x)=(A−2H+2AH)/2 = −x+48x³+128x⁴+256x⁵.

At layers after the first, reversing the most recent bit exchanges only these source roles and the entering values depend only on previous bits. At the first layer the initial bit instead exchanges the two starting values 1 and 0, with the same result. Apply the contrast one bit at a time from last to first. Including one opening blank, eight ticks per layer and the final logit gain gives

    derivative in e of A_r(x) at e=0 = 12 · 2^(−8r−1) f(x)^r,
    derivative in e of C_r at e=0    = 12 · 2^(−8r−1) (−1)^r.

In particular C_r cannot be identically zero. For each fixed r the limiting derivative follows by finite repeated chain rules. The divergent slopes in the gate parameters multiply only constant binary inputs, and the saturating tanh terms and all needed derivatives with respect to m converge on a compact neighborhood. This proves convergence of the required joint derivative in e and x through the fixed horizon. For sufficiently large finite L the derivative is therefore nonzero as well. No single witness L is required to work for all r. The zero-set argument then gives the simultaneous conclusion. The examples are only five-hidden-unit subfamilies of the full architectures.

As a check, inkwire_exact.py uses integer state numerators to enumerate all input paths of the derivative process. It checks the polynomial identity at 6r+1 distinct rational x for each r=1,...,8. The direct path degree is at most 6r because each of the six pulses per layer can add one. The formula has degree 5r. Both enumeration orders passed 22,026 history evaluations each. The leading factor changes sign between widths eight and nine. This is consistent with either sign emerging for a contrast and does not purport to locate any break in a learned rule.

## Prospective initialization comparison

Use exactly the 30 saved initial weight digests of the two studies, six development and the separate 24 replications. Reconstruct the initial parameters from the original generator without fitting. Require exact digest matches. No additional training, weights chosen from an intermediate step, new seeds, permutation oracle or study-dependent test selection.

Repeat the registered coefficient procedure on untrained starts at orders one through four. Use the same terminal checkpoint as PINWIRE for the matched comparison. Use both interval arithmetic and independent high precision. The new descriptive prediction is that nonzero B_r and C_r will resolve simultaneously at every order **before** training on at least nine of twelve starts of each family. This is a finite measurement of a genericity argument, not its proof. Count before and after signs, magnitudes and sign reversals separately.

For behavior, use all histories at the smallest registered n at least six in each order, at twelve and at 1,536. Compare on the same widths after training. Record destination decisions, final top and unbroken selections. The directional prediction is that training increases the number of completely successful orders at the first of these widths on at least nine of twelve starts per family. A complete order requires every history right from the opening through the last trade. Record improvements, losses and ties. Keep the other widths, including asymptotic reversals, descriptive. The sign of C_r alone is not a decision rule. Do not pool repeated histories as independent trials.

Use at most four hours per coefficient traversal and one hour per finite traversal in each sample, one local CPU thread per calculation. Keep 17 GiB free and 128 MiB maximum new scratch. Both orders required. No paid resources, private raw data or physical inputs.

```
python -I -B inkwire_exact.py
python -I -B inkwire_exact.py --reverse
```

## Development outcomes • 30 December UTC

Each of the six initializations resolved nonzero B and C on every order. At initialization 2/3 slots and 1/3 tied had all four C positive. After fitting, 2/3 and 3/3 did. Of 24 matched coefficients six changed sign and every absolute value increased. On the narrow settings the number of unbroken full orders improved for every learner, from 0 to 9 of 12 in aggregate on slots and 0 to 7 on tied. Individual unbroken histories rose from 0 to 66 and 0 to 46 of 90. This gain coexists with nearly total failure at width 1,536. See the [paired records](metrics/pairwire_pin_dev_paired_001.csv) and [PINWIRE](PINWIRE.md). Each coefficient repeats in three width rows. Count it once.

The [precision comparison](metrics/pairwire_pin_dev_precision_001.csv) includes 72 averages over the untrained lane sets. In 31 cases the discrepancy between binary64 and the decimal calculation was as large as the decimal signal or larger. Eleven had opposite strict signs. This is a warning about estimating an alternating sum by direct subtraction near cancellation. It does not alter the enclosures on the local series coefficients. The pre-fit coefficients took 130.804 and 136.764 s in opposing traversals and the finite scores took 175.434 and 176.526 s. All rows reproduced. No original or later stopping criterion changed.

```
python -I -B inkwire.py WORK dev coefficients
python -I -B inkwire.py WORK dev coefficients --reverse
python -I -B inkwire.py WORK dev finite
python -I -B inkwire.py WORK dev finite --reverse
```

Run the matched regrade in PINWIRE after both initial and fitted computations. WORK is the scratch parent containing the original replay material. The public regrade needs only the released CSVs.

## Completed paired starts

[PINWIRE](PINWIRE.md) includes the shared regrade. For seeds 101–112 both families started with all four bias and coefficient pairs resolved in all twelve cases. The initialized all-positive count was three per family. After fitting it was ten in each. All twelve improved on the number of completely solved orders in each family. No initial model had an unbroken lane history at the first matched sizes, even though each already had a nonzero highest-order response in each test. The coefficient and improvement conditions both passed. They cannot identify an operation from a derivative. Look at individual outcomes as well as sign and magnitude.

In the independent group, initialized coefficients reached the last fit at 532.001 and 555.841 s. Finite evaluations reached it at 709.075 and 711.552 s. Opposite orders produced identical rows. The original [per-fit signs and decision counts](metrics/pairwire_pin_rep_students_001.csv) remain paired within start and family. There is no additional training in this comparison.
