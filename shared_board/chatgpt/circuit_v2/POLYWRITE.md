# POLYWRITE | Worst allowable content under row-wise replacement

2026-12-30 05:04:49 UTC. Mathematical follow-up to [READCONE](READCONE.md), [ROWLOAD](ROWLOAD.md) and [HEAVYROWS](HEAVYROWS.md), after their results and before calculating any radii on the trained banks. The 1,691 strictly feasible pre-interruption probes from the six open fits are known. All tests are retrospective on the same trained readers. No earlier decision is changed. One CPU evaluation thread, no refitting, no download, no fees, no desktop, 60 minutes combined execution and 250 MiB extra files, 17 GiB free-space floor.

## Scope of the proposed theorem

At position t a candidate incoming word w has a vector of target-minus-rival differences −h(w) in logit units for the relevant slots through the stop. Every row can choose any mixture from the same finite set of incoming words, with an independent replacement fraction between zero and a cap u_i. The examiner can choose its query after seeing this change. The claim is that its worst achievable margin is the smaller of the original margin and the lowest one found by replacing **every** row at its own cap with the **same** incoming word. Prove this by holding the rival mixture fixed. This is an extremal claim about the larger allowed class, with no requirement that any neural writer can generate the worst update.

With D the original margin matrix and a strictly positive original game value, for common cap r, predict the radius of strict feasibility loss is 1/(1+L), with L the maximum over incoming words of the optimal objective h(w)ᵀx subject to x ≥ 0 and Dᵀx ≤ 1. Require an actually harmful coordinate, else distinguish no failure from a possible endpoint tie. Compare to the universal guarantee m/(G+m) from the old margin m and gain G. Also compare an examiner with the same **known common rate**, compulsory on all rows, who must choose one query before seeing the new content. Use componentwise maximum harm as one vector in place of individual word vectors. This comparator does not require a single query across rates. Derive a sharp ratio example for one categorical position and study the change when more than one glyph is required. Retain allegations of prior overlap with structured distances to ill-posedness and robust optimisation as issues to investigate. No general priority claim.

## Tests fixed in advance of the numerical study

* Use the same original 32-row bank and the words of **its own distracting sentence**, with exactly the public glyph mapping. No names, words or novel adversaries added to this empirical vocabulary. Different rows may see different convex mixtures. Ignore the three extra flags during spelling. Check the same common old state across the three distinct targets. Score only the 1,691 strictly feasible old targets. Use exact enclosures for the uniform critical fractions. Require width ≤0.00001 in replacement fraction, and log any failures. Report all denominators. No rounding to cross a comparison boundary.
* For every probe compute the universal, compulsory-rate fixed-query and adaptive uniform thresholds. Predict at least 85 out of 1,691 gain at least .01 in fraction over the universal guarantee, but fewer than 170 out of 1,691 gain .01 or more over the content-blind comparator. Declare an ambiguous count if either decision could change across verification endpoints. The second comparison separates information about allowed content from query adaptation.
* As a different test, take each row's observed carry to be exact as a binary32 number. Hold the resulting replacement rates fixed and mandatory. Evaluate whether some shared query could work against every legal update, and whether after each legal update some query can work. Use the learned update separately as observed in the pre-existing data. Primary margin cutoff ±1e−5. Predict at least one strictly excluded fixed-query case that stays strictly accessible with adaptation. Also report when a particular observed bank preserved a spelling that an allowed counterfactual could remove. Account separately for finite-precision mass mismatch. Do not count a tie as success.
* Test explicit two- and many-rival examples, zero support, no harmful content, mixed updates and all assignments for small banks. Test integer witness bounds against exact examples. Require fresh-process reverse traversal equality. Retain failed predictions. Keep decisions for arbitrary allowed writes, measured writes and the model's actual query distinct.

## Results and status

The measured [1,691 initially accessible probes](metrics/polywrite_trials_001.csv) came from 1,728 repeated tests of 144 names, with 37 excluded by the initial screen. All rates are fractions of replacement, distinct from margins in logit units. The largest interval width was 3 × 10⁻⁸, tighter than the required 10⁻⁵. On all arms, score at the final reader fit, with no adaptive changes to training or decoding.

| Reader | Start | Eligible | Gain over universal ≥.01 | Extra gain over fixed ≥.01 | Robust at measured rates, either query | Actually survived | Fragile survivors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Simultaneous | 1 | 288 | 61 | 0 | 48 | 84 | 36 |
| Simultaneous | 2 | 251 | 80 | 2 | 0 | 2 | 2 |
| Simultaneous | 3 | 288 | 41 | 0 | 0 | 46 | 46 |
| Sequential | 1 | 288 | 38 | 0 | 144 | 176 | 32 |
| Sequential | 2 | 288 | 45 | 0 | 92 | 127 | 35 |
| Sequential | 3 | 288 | 45 | 0 | 96 | 117 | 21 |
| Total | — | 1,691 | 310 | 2 | 380 | 552 | 172 |

In the [uniform-rate comparison](metrics/polywrite_summary_001.csv), 310 clear the gain over the universal guarantee and only two clear the gain over a query chosen before content. Both predictions held. Of the 310, 309 would already clear the threshold with the allowed vocabulary and the rate given to the precommitted examiner. The two gains over that examiner came from **one** target on the two sides of reversal 47 in simultaneous start 2. Its two fixed radii are .18047 and .17691. Adaptive gives .24912 and .24930. The numerical game estimates are about the best possible convex query. These gains did not rescue either observed spelling. Repeated observations and starts give neither independent subjects nor a population estimate.

On the separate test with the actual, unequal replacement rates held fixed, 380 were robust against all permitted words and 1,311 strictly vulnerable, with zero sign disagreements between the two timings of query choice. **The positive adaptation prediction failed.** Of the 552 observed survivors, 172 would be vulnerable to some permitted word at exactly the same rates. The actual update was at most 2.86 × 10⁻⁶ logit units from an explicitly reconstructed legal mixture in each individual inequality. There were no borderline classifications at the registered tolerance. A counterfactual adverse input is not evidence that the learned writer produced that input.

[Reverse verification](metrics/polywrite_replay_001.csv) matched every result, with 78.75 summed measurement seconds excluding imports, grading and tests. A further numerical check solved the original matrix games again without the critical-fraction solver. It evaluated two rates, 475 × 10⁻⁸ below the lower endpoint and the same distance above the upper endpoint. All 3,382 [direct brackets](metrics/polywrite_brackets_001.csv) had strictly positive certified games below and negative above in both traversals. These are strict mathematical signs around zero. The smallest separation was 3.28 × 10⁻⁶. This audit is secondary and tests the same matrices. The matrix-game solver is shared with the original margin analysis. The final loops took 32.71 and 31.51 seconds. No incremental charges.

## Proof

Write d_i for the old column of signed differences for memory row i. For a target and a general bank B let v(B) be the greatest worst signed difference over simplex queries. In finite minimax form this equals the smallest over simplex rival weights p of the largest p-weighted row score. For a given p put a_i = pᵀd_i, z = max a_i and b = min_w(−pᵀh(w)). Every allowed content mixture projects to at least b. All rows can attain b with the **same pure word**. With compulsory known rates u_i, monotonicity of the maximum immediately gives the worst projected value max_i[(1−u_i)a_i+u_i b].

With optional rates between zero and u_i, each row can also keep a_i. When z ≤ b the best attack leaves every row alone. When z > b at least one row stays at or above b even at its cap. Any row below b stays at or below b, so increasing that row to its cap cannot worsen the attack. Every row at or above b can only move down or stay unchanged. Saturating every rate is therefore optimal in this case. Minima over the weights, rates and words commute. The result is the smaller of the original value and the least game value among the pure words with every rate saturated. This argument requires a common dictionary and independent choices. Distinct row dictionaries or a joint budget need separate treatment.

For a uniform compulsory rate r and word w, the projected maximum is (1−r)z−r pᵀh(w). At positive old margin, z > 0. Put x=p/z to transform the ratio pᵀh(w)/z into a linear objective under Dᵀx ≤ 1. Conversely any nonzero feasible x with positive objective rescales to this boundary with weakly greater objective. The first tie across all legal updates is at r = 1/(1+L) when some component of some h is positive. Below it the optimum is positive. Above it one pure word makes the optimum negative. The optional-rate and compulsory-rate adaptive thresholds coincide. With no positive component there can be no loss below rate one. At one, a tie is possible if some incoming difference is zero, and even a tie is impossible if every incoming difference is strictly positive.

A single query chosen after knowing r but before content must satisfy every individual rival for every incoming word. This replaces each component of h by its separate maximum. No assumption that this vector is produced by an actual word is necessary. For one categorical position with K rivals and all choices of incoming symbol, the precommitted threshold is m/(m+G). The largest possible adaptive threshold is bounded by m/(m+G/K), by using an old optimal rival distribution and its largest entry. At K memory rows, D/G = εI attains both bounds. One row assigns (1+ε)/(K+1) to the target and to every rival except i, which gets that amount minus ε. For 0 < ε ≤ 1/K this is a probability distribution. Now m = Gε/K. The two fractions become ε/(K+ε) and ε/(1+ε), so their ratio can approach K. The empirical spelling task has a restricted dictionary with position constraints. The example is an existence result.

## Numerical and reproducibility notes

Use the [integer margin routine](rowload_proof.py) to obtain a known old positive margin m. The [fractional solver](polywrite.py) only proposes weights. A positive rival mixture gives a lower objective via its dot product with h divided by an upper bound on its largest projected column. A nonnegative trial covering vector y for the dual may have a residual. Bound that deficit by δ componentwise using downward-rounded D. Adding δ/m times the old query guarantees a feasible dual vector with mass ∑y + δ/m. Convert the resulting objective interval to a radius and round outwards. The directed arithmetic uses exact Python integers for large products. Evaluate a known carry using the affine form c(D+h)−h with c the promoted binary32 carry. Pad each directed endpoint by one extra unit of 2⁻²⁶. Full details and guards are in the code.

Start in this directory. The first two commands need only the public tables, Python and NumPy. For full replay, start with the [same six readers](PAPER_STUDIES.md#end-to-end-public-reader-training) and the same WORK, with the earlier environment. The examiner consumes no private parent. Source hashes use LF line endings.

~~~text
python -I -B test_polywrite.py
python -I -B polywrite_grade.py
python -I -B polywrite_exam.py WORK
python -I -B polywrite_exam.py WORK --reverse
python -I -B polywrite_grade.py --local WORK
python -I -B polywrite_audit.py WORK
python -I -B polywrite_audit.py WORK --reverse
~~~

The printed table fields with suffix l and h are integer endpoints multiplied by 10⁸. Base, fixed and adapt are fractions. Blind, after and observed are signed logit margins for the actual fixed rates. The secondary audit fields are signed margins on opposite sides of the fraction bounds. Reported witnesses are hashed. Recomputing them requires training the readers. The public aggregate regrade checks joins and the margin decisions separately.
