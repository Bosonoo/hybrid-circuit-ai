# BUDGETREAD | How much does a positive initial margin restrict a delayed read?

Secondary protocol, 2026-12-30 06:31:05 UTC. Earlier SOURCEHULL results including unrestricted ratios and the word codes are known. No bounded-margin outcomes, for the new questions below, have been computed. Same 144 synthetic message pairs and 32 rows as [SOURCEHULL](SOURCEHULL.md). No fitting, personal inputs, network service, payments or changes to the initial studies.

## Why another bound

A ratio can grow arbitrarily large as an initial margin goes to zero. Fix an old margin floor μ > 0 and require the adaptive critical fraction to be at least θ = 1/(1+b). Among all permitted banks satisfying those two requirements, minimize the critical fraction achievable by a precommitted query. Use the same competing words, single old-line hull, mandatory common replacement rate and unit scale as in [SOURCEHULL](SOURCEHULL.md). Measure θ minus that minimum. This is a **guaranteed separation** for the best constructed example at a specified target θ. It need not be the maximum possible difference over the same banks. A guarantee at a critical fraction refers to survival strictly below it. An actual tie at the endpoint fails strict decoding.

## Endpoints

Cross μ = 1/4 and 1/2 with b = 1 and 2. Thus θ is either 1/2, the largest attainable adaptive fraction, or 1/3. Report a separate exact outcome and constructive witness for every pair and setting. Keep previous reader results unchanged. This is a deterministic geometry test, with dependence among names from one account.

For μ = 1/4, predict that at least 72 of the 144 pairs have zero separation at θ = 1/2, but at least 12 pairs have strictly positive separation at θ = 1/3. Count positive separations, those reaching 1/10, and those attaining the elementary upper bound θ − μ/(1+μ) separately. Report the full table even on a miss. At μ = 1/2, b = 2 the two radii must both equal 1/3. Use this as an algebraic and computational check. A zero separation at θ does not exclude an advantage at another level.

## Calculation and controls

For each incoming harm h, enumerate vertices a satisfying a ≥ 0, Ca ≥ h and sum(a) ≤ b. This truncates the earlier covering polyhedron. Pick one per h and maximize H'x over x ≥ 0 satisfying μ sum(x) ≤ 1 and x'Ca ≤ b at each choice. Maximize over choices to get the largest static price. Nonnegative combinations of actual rows give these constraints at any valid static witness. Conversely use one old column Ca/b per incoming word and one μ times the all-ones column. Proof and executable tests will accompany the result. At b = 1 each harmful word requires unit mass on old words matching the target at every site where the harmful word is wrong. Use that direct method and compare to exhaustive active equations on small systems.

Use exact rational arithmetic and verify both original prices and the initial margin on the constructed banks. Compare small cases against independent active-equation enumeration and every combination of vertices. Check a binary family where the old vocabulary makes at most k substitutions and the new one makes exactly j. Require both traversals on the stored inputs with inverted order in a fresh process. Record difficult cases and report incomplete calculations as such. Allow up to two hours per traversal, one CPU thread, at most 100 MiB additional files and 17 GiB free. Keep the four outcomes separate from [COUNTERNAMES](COUNTERNAMES.md) and the [independent training study](FACTORTABLE.md).
