# SCOREHULL | Integer contractions and the residual outside a span

[Prediction](SCOREHULL.md) at [Archive 357](https://github.com/Bosonoo/hybrid-circuit-ai/commit/728ee57d846bf6fa8687f377bb87d0ca54f3ece2). This secondary study knows the earlier [SCORECONE](SCORECONE_CHECKS.md) outcome. It only assesses a rounding explanation within an already selected sample.

## Two levels of reproduction

Start with public results, LF endings, isolated CPython 3.13.14 without optimization. No inputs outside the study are needed. Set the math thread counts to one and retain 17 GiB free. The first test uses no third-party software. The two scoring runs parse the published integer data, derive the inclusion set independently from the earlier public certificates and decisions, and recompute all strict tests and fractions.

```text
python -I -B test_scorehull.py
python -I -B scorehull.py
python -I -B scorehull.py --reverse --elapsed E1
```

To also reconstruct the contractions, use the trusted CPU rebuild under [SPLITINK](SPLITINK_CHECKS.md). PARENTS and WORK are as there. Run these before the two scoring commands, including their time in the same allowance. E is cumulative seconds for this inspection rounded up. The original two-hour inspection allowance excludes rebuilding earlier work. No untrusted checkpoint is needed.

```text
python -I -B test_scorehull_data.py
python -I -B scorehull_extract.py PARENTS WORK --elapsed E
python -I -B scorehull_extract.py PARENTS WORK --reverse --elapsed E
```

## What each field means

Keys are table, seed, arm, panel, j. The last index numbers histories, zero-based. Neighbours 2i and 2i+1 are partners. Each included row has a partner. The inclusion criterion is the six-question J5 event in [SCORECONE](SCORECONE.md) with both first answers also correct. Only the reference question on each side is examined here. The expected label under the intervention comes from the partner trip. Use the canonical rival list 0 through 22 skipping that target.

* In the matrix tables, g is the upper triangle of the Gram matrix for the terminal unnormalized vectors at 0, 1, 4 and 5 in that order. Each column has its own positive dyadic scaling. The target and rival output rows share one common scaling. x gives the 22 by 4 products of the contrasts with the state columns. The first suffix indexes a rival, the second a column. r0 through r3 index the rivals in the recorded forward obstruction when present, with −1 as padding. b is the upper triangle of the corresponding four contrast Gram matrix, or zero when four are unavailable. No coordinate of a residual or embedding is required to check these data.
* In the queries tables, old and free indicate the existence of an unrestricted strict separator on the recorded scores and on the exact contractions, respectively. exact5 is strict success of the double intervention itself on the contractions. support is the old rival count. certified requires the four original rivals and a common strict sign on their new cofactors, together with a positive contrast on the double. L, D and ratio are exact rational numbers or NA, as defined in the plan.
* Summary rows report counts including zero-sample groups. Repaired and lost count changes in existence, neither an improvement nor a regression of the policy. The L, D and ratio columns summarize recorded failures, other summarizes D on recorded successes and all summarizes D for the entire selected group. Counts exclude undefined fractions separately. Each mid is the exact median over individual questions.

The verifier proves the combined eight-vector Gram matrix positive semidefinite before accepting an angle bound. A zero diagonal in an integer Schur complement requires a zero row. Otherwise the positive pivot times the residual block minus the column outer product gives a positive rescaling of the next complement. This never requires a numerical rank tolerance. Tests cover inconsistent contractions, deficient rank, an exact angle, a strict lower bound and independent projection by rational orthogonalization. Rebuilding the original constrained fits is needed to verify where the integers came from. A geometric certificate alone cannot authenticate a model.
