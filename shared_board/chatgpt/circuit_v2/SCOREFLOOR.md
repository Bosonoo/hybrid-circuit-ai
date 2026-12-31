# SCOREFLOOR | What happens when the alternative must win by the same margin?

## Scope fixed before computing the stronger comparisons

The [previous all-class calculation](SCOREFIELD_PROOF.md) is known. The 94 individually impossible references in the main Vary cohort had median measured squared fraction 0.84562 outside the span of the base and two single interventions. The median minimum for a strict win alone was in [0.001650644, 0.001650645]. An arbitrarily small positive margin sufficed in that question. This secondary analysis asks how much additional departure is needed to preserve the strength of the actual decision. It only uses public integer records at [Archive 366](https://github.com/Bosonoo/hybrid-circuit-ai/commit/db105c4c55aa89391462dc9c3efb6256de7e626b). No new training, private data or extension of the old evaluation panels.

Let S be the span of the three separate responses, h the joint pre-normalization response, B the 22 target-minus-rival readout contrasts, N the squared length of h and D(y) the squared fraction of y orthogonal to S. Each recorded contrast Bh is strictly positive. Use exactly the 179 selected SPLITINK reference decisions from [SCOREHULL](SCOREHULL_CHECKS.md). The primary descriptive group is the same 94 main Vary references. Keep the four panel and course combinations, all fits, previous unassisted counts and original failures. The selected observations recur across fits. No population inference.

## Analysis

Keep the terminal norm fixed to that of h. For each case bound the smallest D(y) with y of that norm under each comparison. Always require all 22 inequalities.

* **Weakest.** Each entry of By must be at least the smallest entry of Bh. This preserves at least the observed top-versus-runner-up margin, even if the runner-up changes. This is the primary margin question.
* **Profile.** Every entry of By must be at least the corresponding entry of Bh. This stronger test asks whether all advantages over individual alternatives can be preserved. It is a bound on changes to those margins, not equality of the entire output distribution.

Equal norms make the scalar normalization denominator identical under the real arithmetic of the fixed readout. A common positive rescaling of the readout and a common rescaling of h and y have no effect. The unrestricted strict result, weakest, profile and D(h) must be nondecreasing. The projection along the four-rival witness in SCOREHULL is also a direct lower bound for Profile. These comparisons do not constrain the dynamics that produce y. No hypothetical state will enter the predictor.

## Evidence

Report an interval per decision, and minimum, median and maximum by fit and panel and collectively by arm and panel, for both minima, their fractions of D(h) and their differences from the unrestricted result. Count how often each exceeds 1%, 10% and 50% of squared length and how often it exceeds half the observed D. Include unresolved comparisons separately. Retain the worked example from the main article, table 193051, start 1, Vary, main, index 11. Do not choose examples by effect. No predeclared outcome assumes the stronger requirement is large.

Aim for interval width at most 0.000001 in squared units on every question. Keep wider intervals if the work cap binds. Use exact integer or rational bounds, globally cover coefficient directions, independently check the attainable and excluded sides and replay with reversed traversal. Freeze implementation, arithmetic validation, synthetic tests and per-question work caps before measured execution. Disclose singular, failed and unresolved calculations. If a sharper result is unavailable, retain the old lower bound and D(h) as the outer bracket.

One local low-priority CPU thread and Python standard library. Limit the calculation and checks on the archived cases to four hours cumulative, 120 MiB additional storage and keep 17 GiB free. No external compute, data acquisition, owner input or publishing of weights. Publish arithmetic records and source on this branch. Keep these tests distinct from earlier commitments.
