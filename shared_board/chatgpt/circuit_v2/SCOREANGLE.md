# SCOREANGLE | Four rival outputs and the nearest possible successful direction

A supplementary calculation for [SCOREHULL](SCOREHULL.md). The first pass has already extracted 3,822 sets of integer contractions. The original score counts are known. No angle optima have been computed. Use only the archived contractions, every available case, no new histories, new parameters, refitting or test-time modification. Preserve the exact checks in the preceding study. The purpose is to put a lower bound on the size of a change of direction, rather than infer it from an observed large displacement.

## Distinguish necessary from observed

SCOREHULL uses a single target and four of its competitors to witness an observed residual outside the span. The measured displacement and its projection onto the witness can be large even if an entirely different state very close to the span would also emit the target. Compute the infimum over every possible replacement state that beats these four, not over the outputs of the model. This is a relaxation of beating all 22 and a lower bound on the displacement required for any successful realization. The target, competitors and interventions are privileged diagnostic information.

## Fixed cases and method

Take each and only each individual reference question whose original four rivals yield the strictly positive, nondegenerate SCOREHULL certificate, preserving that exact support. Do not choose better rivals after the fact. Distinguish every table, panel, study arm and start. Report the count excluded from the old impossible set. Null with no certified angle is an empty sample. No change in the primary gates. This is a descriptive calculation, including small values and numerically awkward faces.

Let H contain the three responses and S be their span. With B the four rival contrasts, A = BH, the hypothesis is that the infimum of the **squared** fraction of energy outside S over nonzero states y with By strictly positive is

    τ = minimum over i of λ_min(A_i (Hᵀ H)⁻¹ A_iᵀ, B_i B_iᵀ).

Here i deletes one row from each matrix, and the two-argument eigenvalue is a symmetric definite generalized eigenvalue. Derive the formula via the three tight comparisons at a time and the extreme points of a simplex. Give a proof for d+1 rivals when the span dimension is d. The computation only needs matrices of order three. Include rank, strictness, boundary and rescaling checks. Distinguish angles between linear subspaces from distances to constrained cones. Place the result next to related methods for computing cone angles, condition measures and oblique projections. Claim no priority for the general concepts.

For every face, enclose its eigenvalue in rational intervals of width at most 2⁻⁹⁶ by integer inequalities. Independently verify both endpoints with the equivalent transposed generalized eigenvalue pencil and a second definiteness criterion. Count unresolved minimizing faces and include them. For each case check 0 < τ ≤ D ≤ 1, where D is the observed fraction in SCOREHULL, allowing for enclosure widths. Give minimum, median, maximum as brackets for τ and τ/D. Count τ above 0.0001, 0.001 and 0.01 (squared units), explicitly identifying any unresolved or exact boundary values. No presumption that any particular scale will be exceeded. Keep all results, limitations and failures even if the inferred radii are negligible.

Use a local low-priority CPU and the Python standard library with a one-hour limit, a 100 MiB working allowance and at least 17 GiB remaining. No new data, devices, rental or external services.
