# TILTCHECK | Recounting the between-powers calculations

31 December 2026 UTC. The [display audit](tilt_review.py) reconstructs the numerical material of the study of sharp entropy ceilings between powers. It uses the [first binary](TILTSTAIR_RESULTS.md), [three-family](TILTTHREE_RESULTS.md), [phase](TILTTHREE_PHASE.md) and [categorical](TILTPRISM_RESULTS.md) analyses, including their negative results. This is an accounting and visualization check. It is separate from their numerical interval kernels and the original arguments.

## Run

From this directory with standard-library Python 3.13 and assertions on, run

    python -I -B tilt_review.py

This prints ten arrays as JSON. The program checks totals, brackets, subsets, ties and representative examples, including the 405 failures across pairs of dimensions and budgets of the separate-minima vertex shortcut. In a copy that includes the typesetting input one can additionally run the following, replacing the last argument with the path to the supplied file.

    python -I -B tilt_review.py --check PATH_TO_FIGURES_JSON

The only other entry in that file is a list of definitions for the three binary constructions. Keep the five figure and five table names distinct. A figure has a series, a table has data. The checks compare strings at the precision specified for display. They do not use plot coordinates or binary floating point to certify a strict win on the cost grids.

## Numerical displays

1. **tietwo.** For four independent bits at bias p, the threshold keeps the words of weight at most 4p if 0<p<1/2. Plot the entropy exponential from 0.14 through 0.36. At 0.25 include all four singletons and the empty set. The limiting value of the entropy exponential there is 256/27.
2. **plaw.** For k=1,2,3 bracket the Poisson mean at which the probability of fewer than k jumps is 1/2. Record the mass at jump counts zero through eight for this illustration. The shift of the horizontal axis is −k.
3. **costtypes.** Normalize the low vertex cost to one and set the threshold to three. Count only pairs strictly below the threshold. The two ties are excluded.
4. **phaseplot.** Use A, B, S, X, Y from the [phase analysis](TILTTHREE_PHASE.md), to ten decimal places. Run the separate rational checker with `python -I -B tiltphase.py` for the area and grid test.
5. **switchplot.** At M=2^j−1 plot the last losing and first winning integer length for the face against the no-free-site halves construction, subtracting eM/2. The line gives the real asymptotic crossing after the same subtraction. It can lie outside the interval at small lengths.
6. **switchcase.** At M=255 give the two optimum values to two places. Check that both stored endpoints round to this display. This table compares two named constructions.
7. **grids.** Compare binary costs in sixths with the full list at the actual strict count and after adjoining 100 free sites. Track the two lost identities by their original length and count.
8. **vertices.** At common tilt and at separately optimized tilts count strict excesses, losses, identities and other exact ties, and the number of problems admitting an excess. Keep the two different units of counting separate.
9. **sizes.** At each alphabet count box histograms, feasible caps, wins by smaller and equal volumes, and successful single replacements. Verify each power case separately.
10. **prism.** Compute the number of site types and of their multisets by binomial coefficients. Compare total eligible, winning identities and strictly inferior cases on the three meshes.

## Full checks

Run the tests and both directions of each reconstruction below. Each line starts a fresh process. No write flag is needed. On the original check machine the six principal enumeration passes together took about 35 minutes. Results depend on the specified finite grids, not random seeds. The ordinal order of two comparable constructions outside those grids requires its own check or a mathematical argument.

    python -I -B test_tiltstair.py
    python -I -B test_tiltthree.py
    python -I -B test_tiltprism.py
    python -I -B tiltstair_check.py
    python -I -B tiltstair_check.py --reverse
    python -I -B tiltthree_check.py
    python -I -B tiltthree_check.py --reverse
    python -I -B tiltprism_check.py
    python -I -B tiltprism_check.py --reverse
    python -I -B tiltphase.py

The [binary proof](TILTTHREE_PROOF.md) and [extension](TILTPRISM_PROOF.md) include results valid for sufficiently large deficits, without an explicit common threshold. The [earlier explicit sufficient length](TILTSTAIR_PROOF.md) has separate hypotheses. The analysis concerns independent sources. No language-model trial or training claim is implied.
