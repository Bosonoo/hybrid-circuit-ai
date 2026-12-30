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

## Calculation

See [proof](TILTFORK_PROOF.md), [finite verification](tiltfork.py), [measurements](metrics/tiltcut_fork_001.csv), [display checks](tiltfork_exhibits.py) and [unit cases](test_tiltfork.py). Run locally from this folder with the standard library and assertions enabled.

```text
python -I -B test_tiltfork.py
python -I -B tiltfork.py
python -I -B tiltfork.py --reverse
python -I -B tiltfork_exhibits.py
```

For each score law build the exact rational odds for all candidates. Enclose the minimum by monotone root signs or evaluate at one. On two sites test for rational square roots directly. For the candidate at site i an independent calculation scores membership in the corresponding rectangle, convolves the integer weights and uses the score-polynomial route. Count equality using a recognized common loss or an exact endpoint, never equality of displayed numbers.

For each of the new families with at least three members, enumerate every path at the least available site probability as in the proof. Use v₀ = 1/(4U), U the upper endpoint for the new constant. This leaves room for the multiplicative discount at binary roots. Clear denominators and powers when comparing paths. At any rational argument take the largest active derivative on ties, giving a right derivative. Bisection on a grid of denominator 2⁶⁴ seeks a point below the lower endpoint of the proposed constant. Scoring all paths at that rational point is sufficient to verify the strict inequality. No claim of an exact optimum over paths is needed. At exp(b) = 2 independently check the finite tilted value against the envelope. Omit the root discount when v falls below v₀.

## Findings

* The 24,354 earlier score assignments contained 117,261 cuts including 111,373 with multiple qualifying words. There were 250 sharp multiword cases across all earlier grids. The 18,849 additional assignments had 89,384 cuts, including 84,168 with multiple words. There were 28 ties, all with two passing words. All 24 product laws admitted witnesses and no comparison remained unresolved.
* Of the 23 products with multiple sites, 11 had a strict improvement over the earlier bound. The four earlier improvements were on C, E, H and P. All seven fresh products improved. Grid A is a single site and has no earlier multisite bound.
* On 11 of the 84,168 new multiword cuts the original projection bound exceeded the sharp second constant. For example T's rare disjunction has projection odds 9801/199, 9801/199 and 99. Its projection bound exceeds 435.27355, whereas the sharp second constant is 396. These are bounds on different classes. The disjunction does not attain the sharp factor.
* The 76,266 new cuts with three or more winners gave 36,486 distinct (law, event) combinations. Across 493,962 paths, every family had a rational certificate and all 76,266 finite tilt checks agreed. The largest path count for any one family was 31. The rounded upward ratio in millionths can equal one million even on a strict certificate, as in grid T. Strictness is compared before rounding.
* Eight unit checks include the two-site crossing, a binary root with a necessary discount, inactive sites, scale invariance, and every monotone family on four bits having at least three members on one particular weighted product. The latter tests only the path computation. The monotone families include cuts not producible by any single additive score.

The two traversals took 188.990 and 194.690 seconds on a shared local CPU. The sorted measurements agreed exactly. These finite comparisons are consistency checks on the calculations. The general claim rests on the elimination and crossing proof. No fit, device interaction, additional paid service or use of private evidence is involved.
