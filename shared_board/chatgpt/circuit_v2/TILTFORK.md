# TILTFORK | The second factor without a tie

This continues [TILTPAIR](TILTPAIR_PROOF.md) and [TILTSPLIT](TILTSPLIT_PROOF.md). We have seen the original score calculations. The proposed proof, the crossing example and the reason to test a rare binary disjunction predate this verification plan. They are mathematical analysis. Only the new numerical checks are specified before computation.

## Prediction

Fix a positive product law μ on finite alphabets, with at least two symbols per site after removing constants. Let rᵢ be the least symbol probability and τᵢ the sum of the two smallest, counting ties. Let wᵢ = 1/rᵢ − 1 and uᵢ = 1/τᵢ − 1. Use

    Qⱼ(v) = (1 + v uⱼ) ∏ᵢ≠ⱼ (1 + v wᵢ) / v,    0 < v ≤ 1.

For any additive score and closed upper cut F of probability p, let C be its optimized exponential Markov bound. Among cuts containing at least two tuples, predict the sharp comparison constant for C/p is

    R₂ = maxⱼ minᵥ Qⱼ(v).

Require strict loss for three or more tuples, including one-sided limits, and sharpness on a pair using two least letters in one site and least letters in the rest. The earlier uniform proof did not handle unequal probabilities at a site lacking a minimum tie. Simply replacing a tied minimum by the next letter in that argument has an ordering problem. On masses (1,1,98) and (1,9), normalized within sites, the two minima are 100 but minimizing the **upper envelope** gives 4500/41. This example is intentional.

## Finite examination

* Reconstruct grids A–Q of [the block study](TILTSPLIT.md). Check the earlier counts and recheck every multiword one-sided decision against the proposed factor. Report the number of multiword cuts, greatest ratio, and all ties by product. Require a two-word witness of sharpness in each grid. Treat a singleton alphabet list, i.e. a single site, by direct event mass.
* Add seven grids. Their unnormalized site weights in index order are
  * R (1,1,98), (1,9)
  * S (1,2,97), (1,8)
  * T (1,99), (1,99), (1,99)
  * U (1,9), (1,2), (1,7), (1,1,98)
  * V (1,2,3,11), (5,1,2), (2,7)
  * W (1,3,19), (1,1,11), (7,9,10)
  * X (1,9), (1,10), (2,15), (3,7), (1,4).
* For each new site take every list over {0,1,2} with minimum zero. Retain ties and site order. Cross the lists, apply the original one-sided examination above each occupied score except the largest and use the true product weights. Keep all comparisons. Report separately how often the projection bound from TILTPAIR alone exceeds the new constant. A test above the new constant would contradict the claim only if it concerned the actual optimized ratio.
* Independently construct conditional products on each distinct new qualifying family of size at least three. Eliminate the varying site of least r, taking the first index on a tie. Branch on every occupied letter and replace negative slopes by zero. Where the top step alone terminates with a zero slope, retain a strict discount on an interval away from zero as detailed in the proof. Seek a rational argument where every resulting comparison is strictly below R₂. Record failures. Additionally check the product inequalities for actual changes of law at finite weights. Report the count of distinct families separately from counts over scores.
* Enclose score ratios and candidate optima by rational arithmetic. Identify exact cases algebraically and preserve unresolved comparisons. Reconstruct R's two orders of optimization. In T separately test a disjunction of rare letters at two sites together with the third rare letter. The bound using projections may be loose there even if the sharp restricted constant holds. No prediction on the overall number of loose bounds.

No learning or external compute. Allow three hours of local elapsed time per traversal, including slower verification, with a fresh reverse traversal and sorted byte comparison. Keep the earlier published results even on a failed prediction here.
