# ROWBUDGET | Smallest banks attaining the bounded separation

Retrospective proof study of the [BUDGETREAD](BUDGETREAD.md) setting μ = 1/4 and θ = 1/3. We had already seen the outcomes on 32 rows and tried candidate small constructions when formulating the test. This is not an independent prediction. The previous four settings, empirical comparisons and failures remain unchanged.

## Result

On 144 pairs of synthetic word sets, require a precommitted critical fraction 1/5, an adaptive fraction at least 1/3 and a strictly readable old bank with margin at least 1/4. Permit only old columns in the convex hull of first-message word advantages and zero. Exactly 137 pairs need two rows, three need three, and four have no solution at any row count. This is a minimum number **for attaining this specific separation**, not for storing the original story. The weights may depend on both messages and the tested target. They need not arise under a common learned writer. All measured reader results are separate.

[Inputs](metrics/sourcehull_inputs_001.csv) · [Rows and cases](metrics/rowbudget_counts_001.csv) · [Six remaining supports](metrics/rowbudget_obstructions_001.csv) · [Two-row proofs](metrics/rowbudget_duals_001.csv) · [Four exclusions](metrics/rowbudget_impossible_001.csv)

## Standalone verification

```text
python -I -B rowbudget_proof.py
python -I -B test_rowbudget.py
```

The [proof checker](rowbudget_proof.py) uses the Python standard library. It imports none of the LP, vertex or training code. Copy it to an empty directory with the input file, counts and two files of inequalities in a metrics subdirectory. This suffices for the first command. The [tests](test_rowbudget.py) reject damaged constructions, missing inequalities, negative weights and inflated bounds. They also check a printed factor-seven construction on pair 17 through all 26 alternatives at each of its six sites.

To recreate the small examples and dual certificates from the full project, use

```text
python -I -B rowbudget.py
python -I -B rowbudget.py --reverse
python -I -B rowbudget_cert.py
python -I -B rowbudget_cert.py --reverse
```

The input letters start at a for the target. Codes b through z identify rivals separately at each position. The 26th rival may be absent. The original roles use indices 0, 1, 2. Number sites and words from zero. Old and new indices refer to distinct codes sorted within the corresponding text. Rival code 1 means b. A coordinate is a site and a single rival. Merge coordinates only when the entire vector of old and new comparisons matches. Use the first representative in site then rival order. The initial follow-up assertion that every site code remained in this reduced list failed before any rows were saved. The resulting check uses representatives. Construction verification still uses every site and every rival separately.

## Small constructions

Write c(v) for an old advantage column, e for all ones, h for a new harm and H for their coordinatewise maximum. Write U for the coordinates where H equals one. At the old margin floor the static price is at most four. The desired thresholds require static price exactly four and adaptive price at most two.

Find two old words v and w such that no incoming word coincides with **both** at some wrong letters, allowing different sites of coincidence with each word. Equivalently, for each incoming word at least one of the old words shares no wrong letter at the same site. Use columns (e+c(v))/2 and (e+c(w))/2. Twice at least one of the columns dominates each incoming harm. Choose two coordinates in U with values (0,1/2) and (1/2,0) across the two columns. The static multiplier giving weight two to each coordinate attains four.

If the old words themselves never share a wrong letter at a site, averaging the two columns attains margin 1/4. Otherwise include the third column e/4. The static multiplier remains feasible. A one-row read cannot benefit from adapting its weights. We obtain 137 exact two-row solutions and three more three-row constructions. Failing this sufficient test would not by itself exclude two rows in the latter three.

## Excluding two rows

At static price four a maximizing multiplier has mass exactly four, all on U. With two rows choose a vertex maximizer. It has at most two active coordinates by linear dependence. One coordinate alone would give equal static and adaptive prices. Normalize on the two coordinates i and j with relative weights p and 1−p.

Every point d in the segment joining the two old columns must satisfy p d_i + (1−p)d_j ≤ 1/4. For each incoming harm h there must be a point d in this segment with 2d ≥ h. Indeed the dual gives a nonnegative row combination of cost at most two dominating h. Complete it to two using a query with initial margin at least 1/4 and divide by two. Also some point on the segment has every advantage at least 1/4.

For the three exceptional inputs, the certificates test 253, 210 and 351 pairs of distinct coordinate profiles. In each orientation, pick a harm with h_i = 1 and show d_i + d_j ≥ 1/2 for all allowed d with 2d ≥ h. If p > 1/2, using d_i ≥ 1/2 gives a strict contradiction. Exchanging i and j rules out p < 1/2. On 808 pairs an inequality for the sum is strict even at equal weights. For the remaining six, two separate harms force the coordinate pairs (1/2,0) and (0,1/2). A segment through those points has a unique point with both coordinates at least 1/4, their midpoint. On a further coordinate the midpoint is bounded above by zero in five cases and 1/8 in the sixth. This rules out the initial margin. The [generation algorithm](rowbudget.py) also intersects exact one-dimensional intervals and tests the corresponding vertex projections.

## Checking a claim without solving an LP

For each claimed lower bound f(d) ≥ l the [generator](rowbudget_cert.py) supplies nonnegative y and z. At zero and each pure old column c, verify the inequality

```text
f(c) − l  ≥  y · (2c − h) + z (1/2 − c_i − c_j).
```

By convexity it holds throughout the old hull. The right side is nonnegative when 2d ≥ h and the optional sum constraint holds. Require z = 0 until the equal-weight conclusion has been established. Use negative f for upper bounds. The file stores integer numerators in weights after the w prefix and in equal, with the common positive denominator in denominator. There are 1,667 inequalities for the three impossible two-row cases.

## Excluding every row count on four inputs

For each selected h certify coordinate lower bounds L(h,k) on d_k for all old hull points with 2d ≥ h, k in U. The same inequality format with z = 0 works. For every k in U the weighted sum over harms is at least one. Yet the coefficient sums are 5/2, 2, 7/2 and 26/9 for the four respective cases, all below four. If a static multiplier of mass four existed, its dot product with any such vector of lower bounds would be at most one, because at least one point in the actual bank hull must satisfy the corresponding harm. Summing with the supplied weights gives the contradiction. This uses 220 additional inequalities. These exclusions prove only that the exact extremum cannot be realized. The sizes of the remaining smaller gaps are computed separately in BUDGETREAD.

## Repetition and limits

The two traversals agreed, including the 814 possible supports, six midpoint failures and 1,887 weighted inequalities. The first exploratory attempt used the same upper bound on both outside coordinates as on their mean. A failed check exposed that the individual bounds can differ. The final arithmetic proof validates them separately and tests their mean. Both changes are retained here as implementation history. No retraining, model intervention or charge. In an additional descriptive check, 1,474 of 1,476 incoming atoms allowed only the old target among the pure old columns at b = 1. Each input had at least one such atom, forcing the static and adaptive thresholds to coincide if full 1/2 protection was required.
