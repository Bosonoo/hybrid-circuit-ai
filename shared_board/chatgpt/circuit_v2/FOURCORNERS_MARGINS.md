# FOURCORNERS | What score changes would remove every complete rectangle?

Secondary quantitative check specified after the [inputs](FOURCORNERS_DRAWS.md) and [original plan](FOURCORNERS.md) and before fitting these models. The original pass marks use strict winners and remain unchanged. The purpose of this supplement is to give a scale to a winner-only test, including zeroes. There is no additional performance cutoff.

## Three radii on the output array

Use the nine main table and start combinations, original orientation, both members with weight decay 0.2. For a rectangle j and common source assignment M, let m(j,M) be the least of the eight taught-answer leads over the best *other* answer. This is a signed score. A complete success needs m greater than the tie threshold t = 0.000001. Keep all 23 competitors in computing winners, including third answers.

Compute exactly

```text
A = max_j min_M m(j,M)
B = min_M max_j m(j,M)
C = max_M max_j m(j,M).
```

These letters are local to this supplement. Comparing A, B and C to t recovers the fixed, worst and best *existence* decisions of the original plan. Convert each x to a radius max(0, (x−t)/2). This is the least infinity-norm logit perturbation required to remove the corresponding existence property. Perturbations are independent at each version, ordered source pair and symbol. An ordered pair that occurs in different matchings gets the **same** perturbation every time. No interpretation as a parameter perturbation or robustness of the input trajectories is intended.

Every decision changes its lead by at most twice the logit bound. Conversely, at every ordered source pair whose relevant lead is above t and at most t plus twice that bound, lower the taught logit and raise its largest rival by the bound. The pair uniquely identifies its row and column, hence has just one target in each version. This construction has no conflicting requirements and acts simultaneously for all matchings. Existing failures can be left unchanged. Thus for any bound, one can make **exactly** the original decisions exceeding this raised threshold survive, while no perturbation within the bound can remove one of those. Applying each monotone quantifier gives the three radii. This calculation uses arbitrary real perturbations after the neural computation.

## A second meaning of an interaction

Let q be (+1,−1,−1,+1) over a rectangle in row-major order, with two assigned labels a,b in the Left convention. For any array z define K(z) as the sum of q times z(a)−z(b) over the four corners. For an array of logits on the complete *unaltered inputs* of the practice set and at any one set of weights, the mean cross entropy on Right minus the mean cross entropy on Left is the sum of K over all six rectangles divided by 300. The normalizers cancel pointwise. This identity does not compare losses evaluated at different weights. For differentiable logits the same identity holds for gradients before clipping. A model additive in row and column for all weights has precisely the same objective on the two courses under full-batch training. Pairwise agreement alone does not force a general recurrent model to have the same objective.

For the two-symbol **difference** restricted to one rectangle the exact per-logit distance to an additive difference is |K|/8. Each of the eight logits has coefficient of magnitude one, so smaller changes cannot annul K. Subtract q K/8 from the a logits and add q K/8 to b. The resulting difference has zero alternating sum, which is equivalent to row plus column on this rectangle. This is a distance for the specified two-class contrast only. It does not impose separate additivity of all 23 scores. If the eight decisions for the two versions are all correct with minimum lead m, K is at least 4m in Left and at most −4m in Right. The distance in each therefore exceeds or equals m/2.

Check the pointwise loss identity at both trained versions for every main pair and report each contribution. Include the cleanly indexed, uninterrupted logits of all 24 changed practice cells and the decisions after state exchange as separate measurements. Do not infer the computation that produced an effect from the size of an output contrast.

## Verification and cost

Use integer units of an exactly representable common binary quantum for each complete table of signed leads, and the same floating-point tie rule as the classifier. Retain sufficient evidence to repeat the calculations without the private weights. Require agreement with all affected archived winners and source configurations. Derive the extrema by one procedure on feasible donor combinations and another on complete assignments. Test on toy examples with negative leads, ties, near-threshold decisions and distinct quantifier orders. Repeat in a fresh process in reverse traversal. Keep the secondary measurement and all rectangle checks within the original total time allowances. No new fits, optimization, data or external services. All misses and any failure of exact replay remain in the record.
