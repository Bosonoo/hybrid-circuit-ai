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

## Clarification of the endpoint

Before examining any BUDGETREAD results on the original message pairs, clarify the phrase “the two radii must both equal 1/3” in the μ = 1/2, b = 2 control. This means the stipulated **lower requirement** θ and the **minimum** precommitted fraction in the comparison. No claim of equality for the actual adaptive threshold of every maximizing bank would be true. In fact a binary target AA with old rows AB, BA and a half-filled AA row can have precommitted fraction 1/3 and actual adaptive fraction 1/2 against AB, BA. The code records any excess over the requirement and retains all cases. No change to the registered inequalities or settings.

## Exact frontier at a specified adaptive level

Let m(D) be the initial margin. Write H for the coordinate maxima and C for the possible old advantage columns, including the target e. With θ = 1/(1+b), assume b ≥ 1 and 0 < μ ≤ 1/b. Let E_b(h) be the vertices of the compact set {a ≥ 0, Ca ≥ h, sum(a) ≤ b}. This is nonempty since the target alone works. For every h choose one such vertex a(h). Maximize H'x over nonnegative x with μ sum(x) ≤ 1 and x'Ca(h) ≤ b for every h. Let Z be the largest optimum over the choices.

**Claim.** Among all old banks with at least one more row than the number of distinct incoming harms, initial margin at least μ and adaptive fraction at least θ, the minimum precommitted fraction is exactly 1/(1+Z). This is an attained minimum.

For the upper bound on the static price, take a static maximizing multiplier x for a feasible bank D. Since a query with Dq ≥ μe exists and D'x ≤ 1, μ sum(x) ≤ 1. Each adaptive price is at most b. Therefore there are y ≥ 0 with Dy ≥ h and sum(y) ≤ b. Expand Dy in old coefficients a. Each column of D used at most unit mass of old words, so sum(a) ≤ sum(y) ≤ b. Moreover x'Ca = x'Dy ≤ b. Minimizing x'Ca over this truncated polytope attains its minimum at a vertex, furnishing a choice for that h.

For attainability, store Ca(h)/b in a distinct row for every h. Store μe in one additional row. Each row has total old coefficient at most one. The latter row proves the margin and unit mass on the appropriate row multiplied by b dominates each h. The maximizing x is a feasible static multiplier. This attains Z by the preceding bound. Extra rows may repeat μe. The simpler construction with all rows e/b gives both thresholds exactly θ. Hence b ≤ Z ≤ 1/μ.

At b=1 an incoming mismatch can only be dominated by unit mass of old words matching the target at every mismatch site. All other coordinates of the harm are −1 at sites where the word matches. At the mismatch sites the remaining coordinates are zero, automatically dominated. Thus the feasible vertices are single matching old words. A harmless atom equal to the target also allows zero. For b=2 append −sum(a) ≥ −2 and an auxiliary nonnegative variable with coefficient one in every constraint. Enumerate the vertices as before, then retain exactly those on the face where the additional coefficient is zero. Jointly dominated choices are removed only after intersecting the budget.

## A binary check

For a length-L binary target take all old words within k flips, and incoming words with exactly j flips (1 ≤ j ≤ L). Put r = min(k,L−j). At b=1 the largest static price is 1/max(μ,(j−r)/(j+r)). To see this, normalize any nonzero multiplier to a probability vector p. For a fixed set of j incoming flips the least projection of a permitted old word is one minus twice the sum of the largest r weights outside that set. The hardest incoming set removes the j highest weights. In sorted order the sum of weights j+1 through j+r cannot exceed r/(j+r). Equality holds for uniform mass on j+r sites. Maximize the multiplier's scale subject to this worst projection and the positive margin constraint. All component maxima are one. This proves the formula including r=0.

## Results and replay

Both fresh traversals reproduced every [bound and construction digest](metrics/budgetread_bounds_001.csv) and [summary](metrics/budgetread_summary_001.csv). Forward 148.050 seconds. Reverse 132.512 seconds. No paid work. The predeclared zero and positive count tests at μ = 1/4 both hold.

| Initial floor | Required adaptive fraction | Positive separations | At least .10 | Largest separation |
| --- | --- | ---: | ---: | ---: |
| 1/4 | 1/2 | 0 | 0 | 0 |
| 1/4 | 1/3 | 143 | 140 | 2/15 |
| 1/2 | 1/2 | 0 | 0 | 0 |
| 1/2 | 1/3 | 0 | 0 | 0 |

Each row represents the same 144 pairs. In the second row, 140 cases have minimum precommitted threshold 1/5 while preserving an adaptive threshold of at least 1/3. All 140 constructed banks attain the initial margin floor exactly. For pairs and original roles (11,1), (11,2), (35,2) and (47,0) the separations are 1/21, zero, 1/12 and 2/33. In the control with floor 1/2 and adaptive requirement 1/3, all comparisons give the predicted zero. The constructed adaptive price meets its imposed ceiling in every row. In general it may fall below it. The follow-up [ROWBUDGET](ROWBUDGET.md) determines how many rows the strongest 140 results actually require.

With a clean LF checkout, run the following in this directory. No old model files or external libraries are needed. To display a particular witness use the example flag and input number 3 × zero-based pair + original role, without the write flag. Lifts are integer numerators followed by a common denominator, in the ordering printed by the command. The row for a given incoming atom uses those coefficients divided by b.

```text
python -I -B test_budgetread.py
python -I -B budgetread_study.py
python -I -B budgetread_study.py --reverse
python -I -B budgetread_study.py --example 51
```

## Extending to all levels

For a fixed floor, let f(θ) be the minimum precommitted threshold for banks meeting adaptive level θ, for θ from μ/(1+μ) to 1/2. Over the same banks with the margin constraint alone, the maximum possible absolute difference equals the maximum of θ−f(θ). Every bank supplies its own adaptive threshold as a candidate θ. Conversely, each θ is met or exceeded at a bank attaining f. Compactness and the positive margin give existence. On a grid containing both endpoints with largest spacing δ, the largest grid separation is at most δ below the true maximum. Round any optimum down to the grid. The first term decreases by at most δ and the weaker constraint cannot increase f. The data above use just the two stated levels. They are not a dense grid evaluation.
