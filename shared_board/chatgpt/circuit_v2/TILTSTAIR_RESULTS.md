# TILTSTAIR | Finite checks and two misleading shortcuts

31 December 2026 UTC. [Predictions and grids](TILTSTAIR.md) fixed at 5b9f882fc6a876a9eb8f95e8c7ac23672d6a5ced. See the [research proof](TILTSTAIR_PROOF.md) for the uniform finite result and the eventual theorem. The refinement locating the switch to within a vanishing error in **real** length was derived separately after the initial specification. Numerical checks here do not establish any theorem about all dimensions.

## What is being maximized?

Use the exponential of the entropy of a product of n binary laws. Cap the number of words at least as probable as the geometric mean under that source by M. Earlier exact ceilings for powers of two did not resolve intermediate caps. Write r=floor(log₂ M). The b=r candidate allows r fair bits and the same small probability of a change at every other site. The other candidates allow b fair bits and a controlled number of one-coordinate changes with half the cost of the other changes. Keep all ties when counting words of the actual law. In the optimization the strict cut is a limit of attainable counts, as shown in Section 2 of the proof.

**First shortcut.** Merely rounding the cap down to a power of two can give a ceiling that is too low. For M=n=255 take 254 costs of 1/2 and one cost of 1. The achievable limit exceeds 118,248.35 while the seven-fair-bit construction gives less than 86,115.11. When n rises from 349 to 350 the ordering of those two named constructions reverses. This alone does not certify that no other score beats them there. For an explicit proven flat range apply the bound n≥8M+r+1, giving n≥2,048 for that cap.

**Second shortcut.** A leading asymptotic formula can pick the wrong construction at finite length. Of 4,991 distinct (n,M) comparisons it selects the winning candidate in 4,856. In 134 of the 135 remaining cases it chooses the face too readily. At M=96, n=12 the leading comparison instead chooses b=3 but the face wins. The largest tested cap with a discrepancy was 501. These are design points, not independent statistical samples.

## Counts

The [cost grids](metrics/tiltcut_stair_costs_001.csv) cover 39,078 multiplicity vectors before filtering and 12,017 within the specified range. Of these 11,901 were strictly below the best construction. All 116 agreements are exact identities of the winning shape at that count. No interval comparison on the grid was unresolved. There were no excesses, including at small sizes to which the eventual theorem need not apply.

| Cost spacing | Eligible vectors | Strictly below | Same winning shape |
|---|---:|---:|---:|
| One quarter | 8,833 | 8,723 | 110 |
| One eighth | 3,184 | 3,178 | 6 |

There are 504 groups, one per denominator, dimension and actual count. The signed inequalities are checked on the original integer bounds. Columns best_low and best_high enclose the greatest tested grid value **at that exact count**, which can fall below an optimum with a **cap** of that size. The digest commits the sorted tuples of multiplicities, classification and outward-rounded bounds. A missing details table means that there were no excesses or ambiguous intervals.

The [candidate comparisons](metrics/tiltcut_stair_caps_001.csv) evaluate 40,498 values. All maximizers were distinguished from all rivals using outward bounds. Every one of the 1,024 tested cases inside the finite flat range gave the face. The face wins at 3,760 of 4,991 pairs. The winner is b=0 distinct from the face at 704 pairs, b=1 at 282 and b=3 at 245. Of the 3,559 comparisons with M≤n+1 none needed an intermediate b. At M=15 and n=8 the intermediate b=1 gives more than 109.17 whereas the two end choices both give less than 97.66. The cap sweep records the largest displayed construction even outside the range with an explicit finite theorem. The column mask sums 2^b over the candidates whose intervals still meet the best lower bound. The column joint indicates agreement with the leading formula, which is not an exact prediction.

The [switch comparison](metrics/tiltcut_stair_switch_001.csv) brackets 32 changes between the face and b=0. At M=1,048,575, the largest visited cap, the face first wins at 1,425,176. Section 10 proves the ordering cannot reverse again for these two choices. The check makes no optimization over untested score shapes.

## Verification

All code runs on standard-library CPython 3.13.14, 64-bit. Keep assertions enabled and run from the V2 directory.

    python -I -B test_tiltstair.py
    python -I -B tiltstair_check.py
    python -I -B tiltstair_check.py --reverse

The [arithmetic](tiltstair.py) uses a common dyadic scale of 2^112. It brackets the positive root of the log derivative using integer signs after clearing denominators. The numerator is bounded at both ends and divided by the opposite denominator bounds. Product powers round outward after every multiplication. CSV columns ending in low and high use units of 10^−10. Distinct endpoints describe an enclosure. An overlapping enclosure does not by itself prove equality. [Eight controls](test_tiltstair.py) include exact rational evaluations at the two ends and midpoint of root boxes, counting actual words under genuine product laws just to one side of the root, and a dyadic root.

[The checker](tiltstair_check.py) uses two enumeration schemes and two strict counts. Only the initial write used the additional switch --write. First passes took 21.37 and 22.54 seconds. The second initially enumerated axes in descending order without an exact reversal of every multiplicity vector. We then required exact opposite **vector order**, strengthened the test and ran both passes again in 21.54 and 21.49 seconds. All archive bytes matched. The integer derivative and interval kernels are shared between traversals. These are consistency checks, not two independent proofs. Local CPU only, no additional paid costs.
