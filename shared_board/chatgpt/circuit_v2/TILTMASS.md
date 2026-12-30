# TILTMASS | Sharp product factors at arbitrary symbol frequencies

2026-12-30 UTC. Follow-up after [TILTSHADOW](TILTSHADOW_PROOF.md). Earlier tests were uniform, and used weighted laws only to examine the deletion inequality. This is a separate proposal about actual tail probabilities at a nonuniform product reference and their separation from extremality.

## The proposed comparison

Take independent draws on k finite alphabets, each with at least two letters, with positive symbol probabilities. Let rᵢ be the least probability at site i, wᵢ=1/rᵢ−1, p₀=∏rᵢ, H(z)=∏(1+wᵢz). For a sum of arbitrary one-site scores, take the probability p>0 of a closed upper tail, and the ratio of the best exponential upper bound C to p. The conjectured sharp factor for a given reference product is

    R = min H(z)/z over 0<z≤1,   z₀ = the minimizer.

For k≥2 we also predict

    C/p ≤ R / (1 + (z₀/k)(1−p₀/p)).

In particular, a tail containing two or more words loses a definite fraction from the optimum. We do not claim the sharp second-best value. For k≥2 the limiting extremizers should be exactly those strict cuts that isolate a tuple of least mass, with every one-site deviation giving the same lower score right at the excluded threshold. Interpret C here as the continuous limit from thresholds decreasing to that excluded value, keeping those ties outside. Check the special case of two uniform bits and the different attainment statement for one site.

The same best global constant should hold for the pointwise comparison of the exponential of the negative Cramér transform and halfspace depth with indicator-vector coordinates for each letter. No restriction to a one-parameter family of directions in this latter comparison. Dependence between sites is outside the statement.

## Tests before looking

1. Use the following integer weights within sites, normalizing each site by its total. Keep the order of the letters.
   * A (1,2,4)
   * B (1,1) (1,1)
   * C (1,2) (1,3)
   * D (1,2,3) (1,1) (1,4)
   * E (2,3) (2,5,5) (1,1,1,1)
   * F (3,4) (2,3) (1,3) (1,1)
   * G (1,1,1) (1,1,1) (1,1,1)
   * H (3,5,7) (2,3) (2,3) (2,5)
2. At each site take every score vector in {0,1,2} with minimum zero, including the constant vector. Combine all labeled choices and examine every nontrivial cut immediately above a distinct score value as in [TILTCUT](TILTCUT.md). Include weighted ties, count distinct score polynomials separately, and preserve assignments and multiplicities. Check the new bound with rational brackets. For k≥2 check every tie with the predicted supremum against the actual score assignments, including unequal frequencies. Handle nonrational minimizers by checking equality algebraically when a common score rescaling yields the extremal profile. Retain any unresolved or failing cases.
3. Independently bracket the optimum over z and compare with the score polynomial on the least-mass example. Validate the one-step projection inequalities directly on the full grids at a fixed rational exponential tilt of 2. Use a second implementation to check the multiplicity and fiber-mass inequalities in the proof. One-site, dependent-support and zero-score cases serve as controls. Report the effect of having at least two words even when the predicted deficit is modest. Do not use one-direction measurements as proof of the all-direction depth claim.
4. CPython standard library with assertions. Run in two fresh processes with opposite traversal order and require identical sorted tables. Local CPU, two hours combined cutoff, no new model training, data or rented resources. This follow-up does not change the original product scores or the ongoing learning experiments.

## Implementation

See [the proof](TILTMASS_PROOF.md), [independent score and optimum brackets](tiltmass.py), and [controls](test_tiltmass.py). Use CPython with assertions. The final two commands compare to public tables without writing. Add --write to the initial forward command only if generating a new table in an empty metrics folder.

    python -I -B test_tiltmass.py
    python -I -B tiltmass.py
    python -I -B tiltmass.py --reverse

The score calculation brackets the derivative in exp(b). The comparison polynomial brackets its minimum in exp(−b). In the penalty term take the upper endpoint of z for certification. Ties are handled exactly by checking the rescaled spectrum. The projection and fiber controls inspect every labeled assignment on its original coordinates. At k=1 use the elementary probability bound.

## Finite results

The [predictions](https://github.com/Bosonoo/hybrid-circuit-ai/commit/9842640db983763b8c5037ae17e9523a496a7d31) and [proof and implementation](https://github.com/Bosonoo/hybrid-circuit-ai/commit/7cdf871df83a25691f1c07d253c566de44ad85a1) preceded this follow-up. The forward and reverse [weighted checks](metrics/tiltcut_mass_001.csv) gave the same sorted bytes, in 24.130 and 24.896 computation seconds respectively on local CPython 3.13.14, excluding startup and final file checks.

* 16,578 labeled score assignments across eight reference choices, 75,240 nontrivial one-sided cuts. Counting weighted score polynomials once per product gives 2,736 polynomials including constants, 12,101 distinct cuts. No interval violated the comparison or remained unresolved. All 21,196 projection equalities at the fixed test tilt are counted separately from optimal tail ratios.
* 84 one-sided ratios met the product optimum, counting assignment multiplicity. Two were on the one-site control. All 82 remaining ties isolated a least-probability word and gave all one-site deviations the same score on the excluded level. There were 70,716 cuts with at least two qualifying words. None attained the full factor.
* On H, the unequal four-site product, the maximum ratio lies in [22.005742,22.005743]. The upper bound restricted to at least two tuples lies in [21.608867,21.608868]. The maximum observed in this subset on the grid lies in [17.549007,17.549008]. The restricted upper bound is not certified sharp. With dependent fair bits of joint masses 1,15,15,1 in units of 1/32 the limiting ratio 32 exceeds the product factor 4, as intended in the negative control.
* No learner or paid machine. The proof concerns independent reference choices. Fluency, reasoning ability and generalization do not follow from these bounds.

[Exhibits](tiltcut_exhibits.py) reconstruct nine tables across the three studies. Run with CPython, assertions enabled and the eight public CSVs under metrics. Pass --check followed by the article figures.json to compare all nine.
