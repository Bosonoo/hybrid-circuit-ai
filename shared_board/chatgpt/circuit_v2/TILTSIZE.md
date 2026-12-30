# TILTSIZE | A depth bound with no ambient dimension

A follow-up to the [projection bound](TILTPAIR_PROOF.md) and [two-tuple solution](TILTFORK_PROOF.md). These use a number of sites. Can the **information of the event itself** replace the dimension? The prior unrestricted and two-word results, the older score grids, preliminary floating point checks on randomly weighted binary scores and a numerical exploration of one induction step are known. The argument below was developed before this new test. This is a mathematical check, with no learning, external service or change to previous tests.

## Predictions

Take independent fair bits with arbitrary single-bit scores. Let F be the nonempty event that their sum S reaches t. Allow the limit from thresholds just above t, excluding equality. Write p for its original probability, d = log₂(1/p), b ≥ 0, Z = E exp(b(S−t)), W = E [1_F exp(b(S−t))] and v = p/W.

1. At **every** tilt, Z/W ≤ (1+v)^d. Predict the same inequality on biased binary products if the higher score at every site has at least half the reference probability. This last hypothesis matters.
2. Thus C = inf Z satisfies C/p ≤ B(d), where B(d) = 2^d up to d = 2 and d·(d/(d−1))^(d−1) thereafter. This is sharp on every fair cube of dimension n for p = 2^(−r), r an integer from 0 to n. For d > 2 a non-face of the cube has strict loss, including excluded-level cuts. No claim that this interpolation is pointwise sharp at nonintegers.
3. On a fair cube, if at least 2^(n−r) tuples qualify, the sharp factor is B(r). For d > 2 equality in the one-sided comparison requires a face, with all of its nearest outside neighbors on the excluded level. The depth application gives a dimension-free inverse in terms of the Cramér transform. The leading multiplier of the large-transform loss is e/log(2), with natural logs. Test the finite-dimensional sharp examples separately.

The proposed proof recursively splits one bit and compares two divergences. A scalar inequality compares the entropy of the split to the change in the tilt parameter. Its preliminary numerical investigation motivated a determinant integral for two logarithms. Neither that exploration nor repeated examples will count as a proof.

## Checks fixed here

* Fair cube. For n from 2 through 12 use every nondecreasing list of losses on 0,…,4 with at least one positive loss. The score is minus the sum of losses on selected bits. Include every excluded occupied level that leaves at least one passing word. Enclose the optimized score ratios as on the previous grids. Check the real argument bound and the sharp integer envelopes. Separately count equality by the analytic cases, powers of two and contradictions. Include the full event when checking the envelope at r=0.
* Unequal probabilities. For n from 2 through 6 choose all multisets of site types with losses 1,2,3 and probabilities of taking the loss 1/2, 1/3, 1/5. Check every excluded level giving positive mass. The direction of the bias favors **higher** scores. Include a negative control with a rare favorable bit and at least two sites.
* Direct finite tilts. For all lists above take exp(b) = 5/4 and 2 and verify the first inequality also including the same score level in a separate closed cut when the excluded event is nonempty. Use rational enclosures for logs and algebraic certificates for equality. Directly check a grid of the conditional split inequality with lower-score prior r from 1/8, 1/4, 3/8, 1/2, lower-score fraction within F from r·j/24, j=1,…,23 and v from i/32, i=1,…,31. Use 17 equally spaced positions of the conditional tilted fraction from its lower to upper feasible endpoint. Endpoints may represent only formal split parameters. The bounds involving log₂ must retain their change of base.
* Compute numerical examples of depth loss at codimensions 2, 3, 4, 6, 8, 12, 20, 50, 100 and 1,000. Preserve both the codimension and the ordinary dimension estimates. Run both traversal orders in fresh processes locally with four CPU hours allowed per traversal. Preserve contradictions and unresolved comparisons if encountered. No new training data or secret inputs.

Rounding for displays is separate from comparisons. An overlap of two enclosures does not certify equality.

## Checks

[Proof of the dimension-free estimate](TILTSIZE_PROOF.md) · [Driver](tiltsize.py) · [Ten tests](test_tiltsize.py) · [Results at all 88 integer restrictions](metrics/tiltcut_size_faces_001.csv)

* The [lists and comparisons](metrics/tiltcut_sizes_001.csv) contain 6,171 fair lists, with 112,410 optimized comparisons. Of these 40,841 have d > 2. There were 220 equalities in this range, all using a common gap on the fixed coordinates, with no other positive losses. All 88 sharp count envelopes matched. A first run incorrectly initialized the full-event witness size to one instead of 2^n. An assertion caught that mistake. It was corrected before completing the first grid. The formula and original panels were unchanged.
* On 4,995 mixed lists the program checked 50,302 optimized comparisons. Of 9,120 beyond d = 2, twelve had equality. Sites can recur and the mixed palette includes fair bits. Across both sets there were 96,470 endpoint equalities at d ≤ 2 and 66,010 strict optimized comparisons. The two tilts and both tie conventions gave 650,848 further checks, 22,332 full events, 646 other exact equalities and 627,870 strict inequalities. There were no contradictions or unresolved comparisons.
* The [conditional tests](metrics/tiltcut_size_split_001.csv) gave positive slack in all 48,484 formal comparisons. The last two columns enclose the smallest slack at each prior in trillionths. The [inverse comparison](metrics/tiltcut_size_cost_001.csv) uses the transform at the limiting examples, with the j=2 quotient by zero left blank. For example B(12) is between 31.250388 and 31.250389 even in a 1,000-bit ambient cube, where B(1000) exceeds 2,716. These are worst-factor bounds, not estimates of a typical prediction error. The [adverse control](metrics/tiltcut_size_exception_001.csv) violates the binary formula when the bias is reversed. Two rare maximizing letters give a factor of 60 with d=8, compared with B(8) below 21.

For integer spectra the stationary exponential sums use 52 fractional bits in the derivative bracket. The direct comparisons use logarithm intervals at scale 10^20, including the binary change of base. In the optimized comparisons log B(d) above d=2 is d log d−(d−1)log(d−1) and increases with d. A tie requires an exact derivative, spectrum or integer-power check. Machine table endpoints except the split test are in millionths. The earlier scale estimate in the depth table uses 1,000 as its dimension. All scripts here use CPython 3.13 with assertions and the local standard library only.

    python -I -B test_tiltsize.py
    python -I -B tiltsize.py
    python -I -B tiltsize.py --reverse

Forward and backward traversals took 289.494 and 320.317 seconds. The sorted outputs were identical. The [follow-up question](TILTSCALE.md) uses a different base for the logarithm and different local estimates.
