# LOSSPACK | Can the full interval of adaptive thresholds be certified?

Follow-up fixed 2026-12-30 07:00 UTC after the [BUDGETREAD](BUDGETREAD.md) and [ROWBUDGET](ROWBUDGET.md) tables. The two adaptive levels on each prior margin are known. We have seen example constructions and the old and new words. The new continuous bound and optimization have not yet been tested on these 144 inputs. This is a mathematical extension on the same material. Preserve every earlier gate and replay.

## Question and predictions

For each pair of word sets fix a margin floor μ at 1/4 and separately at 1/2. Use the same normalized categorical model with 32 rows from the old hull. What is the maximum **actual difference** between the adaptive and precommitted critical common replacement fractions over that hull, optimizing the required adaptive level as well? Repeated words share a spelling. Include every one of the 144 previously specified pairs, including the four negative controls at the old extreme.

Predict that the packing upper bound below, with a matching bank, certifies the exact maximum for at least 72 inputs at each floor. Separately predict that on at least 12 inputs the actual optimum is strictly above the larger of the two previous fixed-level separations at μ=1/4. Report all validated lower and upper bounds and unresolved cases. Require fresh reversed replay and exact arithmetic. The existence of two previous witnesses limits the surprise of a gain. A bound above the previous maximum alone does not count. No change to the reader or claim about an improved learned query.

## Proposed certificate before computation

Include the empty column and omit the all-correct target in the loss matrix L with entries one minus old advantage. Each harm h restricts a nonnegative packing z by (Lz)ₖ ≤ 1 at the coordinates where h is one. For the upper bound retain only harms for which every non-target column is constrained somewhere, so that the packing is bounded. Every pair has one or more such harms by ROWBUDGET. The empty column gives a feasible unit loss on all coordinates.

For a probability vector p on comparisons let a(p) be the least across retained harms of the largest p·Lz. Let r=p·H for coordinatewise maximum harm H. A static optimal multiplier has direction p and mass 1/w, with μ≤w≤1 and r>0. If adaptive price is b, for each h there is a bank mixture d dominating h/b, by completing the corresponding positive cover to mass b. Thus p·d≤w. At coordinates with h=1, the loss 1−d is at most δ=1−1/b. Scaling the coefficients by 1/δ gives a feasible packing, so 1−w≤δ a(p). At δ=0 a retained harm forces the target. Consequently the gap is at most

    (a−1+w)/(2a−1+w) − w/(w+r).

On [μ,1] this expression has its maximum at an endpoint. The ratio of the positive and negative derivative magnitudes, (a/r)((w+r)/(2a−1+w))², is nondecreasing. At 1 the difference is nonpositive. At μ call it F(a,r). It is increasing and concave in each quantity, with no mixed term.

First optimize a(p) on the coordinates H=1 and call its maximum c. Then take k = μ(2c−1+μ)² / ((1+μ)²(1−μ)). If the maximum of a(p)−k(1−r) on the full simplex equals c, concavity certifies an upper bound F(c,1). Otherwise use the tangent bound with the actual excess, capped by the elementary limit. Both optimizations take one vertex per retained harm and solve a linear program, with the same branch and bound idea as SOURCEHULL.

Attempt equality at δ=(1−μ)/c. The maximizing p is a witness if each harm including those omitted admits nonnegative old coefficients of mass at most one with losses at most 1−(1−δ)h and p-weighted loss ≥1−μ. Include a spare column μ times the correct word. Check the resulting bank against all harms, the static bound and the margin. If a construction fails, retain the old bounds or any additional rigorously feasible witness. Any refinements after seeing these results will be described separately.

The controls include the solved ternary example, old target alone, small direct enumerations and comparisons with the two previous adaptive levels. Use a single CPU process with at most three hours for two passes, ≤100 MiB new files, no rentals, no access to held FACTORTABLE predictions or private artifacts. Stop on an inconsistency.

## Results

The preregistered [bounds](metrics/losspack_bounds_001.csv) and [summary](metrics/losspack_summary_001.csv) met the first prediction at both floors. The second prediction **failed**. The study did not establish twelve improvements. Even counting all five open cases, at most six were then possible.

| μ | Exact by packing and construction | Strict gains proved | Median lower bound | Largest lower bound | Largest upper bound |
|---|---:|---:|---:|---:|---:|
| 1/4 | 139/144 | 1 | 2/15 | 24/155 | 3/10 |
| 1/2 | 144/144 | 143 | 1/15 | 1/12 | 1/12 |

A strict gain means the optimal difference exceeds both previously examined fixed-level separations at the same margin. At μ=1/4 the single proved improvement was account 28, role 0, c=5/3. Its adaptive price 20/11 gives critical fraction 11/31. The static critical fraction is 1/5, leaving 24/155. For 138 of 144 inputs c=3/2. At μ=1/2 both earlier fixed-level separations were zero at opposite endpoints. The much larger number of gains at this floor reflects that design. These are differences between optimal margins of safety in a mathematical read problem. They do not measure trained recall.

### Reproduction

Run from this directory with Python 3.13, standard library only, assertions enabled.

```text
python -I -B test_losspack.py
python -I -B losspack_study.py
python -I -B losspack_study.py --reverse
python -I -B losspack_study.py --example 84
```

Four tests passed. A tiny direct enumeration exercised 136 inputs, 20 without a bounded packing and 116 with one. All 464 comparisons with earlier levels respected the bounds. The original table calculation took 98.714 seconds and reversed replay took 81.340 seconds. Both file digests agreed. For the five unclosed entries see [GAPCURVE](GAPCURVE.md), a subsequent proof using a different approach. The original table and thresholds here remain unchanged.
