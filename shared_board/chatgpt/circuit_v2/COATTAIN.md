# COATTAIN | When does waiting to choose a read help?

Secondary mathematical work, 2026-12-30 05:21:43 UTC. [POLYWRITE](POLYWRITE.md) endpoints are known. In particular lower minus upper bounds show 53 definite strict increases over the precommitted threshold and only two material increases at .01. No new fitting or held families. Freeze this validation plan before obtaining exact results. The original predictions and practical threshold stand. The study is about access with the best allowed reader.

## Claim to test

For a fixed dictionary of signed rival harms, knowing a **uniform compulsory** replacement fraction before choosing a read is the comparison. When the old bank is a probability table, let n be the number of rows and h* the componentwise maximum harm over words. There must be a harmful component and the old optimal margin must be positive. The conjectured sharp supremum of the adjustable to precommitted **critical fraction ratio**, over all such old probability banks, is 1/α. Define α as the infimum of max(0, max_w p·h(w))/(p·h*) over probability vectors p on at most n rival constraints having p·h* positive. If α is zero the ratio is unbounded. Allow a supremum without a maximum. Old rows have arbitrary categorical marginals, and need not be obtainable by writing only the incoming words. This distinction matters for a finite trained reader.

* At a single categorical position with the full alphabet and K rivals, predict the sharp factor min(n,K). Prove necessity and construct probability banks approaching it. Explicitly check the binary and one-row cases. Consider two required positions with differently constrained harmful words. Check an example in which the ratio is unbounded even with just two rows, and embed it with an unchanged stop. A ratio can grow while absolute gains stay small.
* At a given bank, predict equality of the two radii exactly when at least one maximising witness for the componentwise harm has all its positive coordinates attained by one word simultaneously. An arbitrary optimal witness can give a sufficient test for equality. Absence of a shared word on a chosen witness alone cannot prove strict improvement.
* Compute **exact rational** fractions for all 1,691 previously admitted decisions from the binary32 old banks interpreted as real numbers. Compare with all three earlier directed intervals. Record any disagreement, the number of strict gains and gains ≥.01, the active support size of a deterministic exact witness, and whether a shared word exists on that particular support. Check both directions in the presence of ties and degenerate cases on independent constructed examples. Preserve the 37 previously ineligible cases. Do not introduce a new positive effect gate or claim statistical independence.
* Require exact primal and dual feasibility and equal objectives. Test the construction on small hand-solvable games and compare to independent vertex enumeration on small integer banks and dictionaries, including degeneracy. Verify the full measurement in a second, reversed pass in a fresh process and reproduce the public verdicts. No private inputs beyond local reconstructions of the six open readers. Use one CPU thread, a two-hour combined validation limit, ≤200 MiB additional data, no rentals, and keep the local 17 GiB reserve. On failure keep the earlier interval results and identify what failed.

## Scope

This is a specific geometry of common incoming words, a simplex read and a bound that depends on the number of old rows. Adjustable optimization already studies the advantage of adapting decisions and sharp geometric factors. The analysis must identify the overlap and restrict any claim to what is distinct.

## Theorem and derivation

Write D for the old target-minus-rival matrix with a column per memory row. All gains can be divided out. Thus each slot of column i has entries D_ki = P_i(target) − P_i(rival k), with the slot implicit in k. D need only be real for the upper bound. Require a positive pre-write simplex margin. For a dictionary W, write h(w) for the negative signed differences of an incoming word, and h* for the coordinatewise maximum. Assume at least one h*_k > 0. For p in the probability simplex over rivals set

```text
z(p) = max_i (Dᵀp)_i > 0
H(p) = max(0, max_w pᵀh(w))
L_F  = max_p pᵀh* / z(p)     L_A = max_p H(p) / z(p)
R_F  = 1/(1 + L_F)           R_A = 1/(1 + L_A).
```

F chooses a single read after learning the uniform compulsory rate but before the content. A can adjust the read after observing the updated bank. The [common-word reduction](POLYWRITE.md#proof) handles independent row mixtures. The zero in H has no effect on the positive maximum. With α defined above, **the supremum of R_A/R_F at n rows is 1/α**, with 1/0 interpreted as infinity. The upper bound allows all old matrices. Even the narrower class of old rows made of categorical distributions attains that supremum as a limit. The words in W restrict only the possible updates. The sharpness proof does not require old rows to be mixtures of those same words.

For the upper bound maximise xᵀh* on the compact polytope x ≥ 0, Dᵀx ≤ 1. Compactness follows from the strictly positive lower bound on z. There is an extreme maximiser with at most n positive entries, because more entries than inequalities of the second type leave a nonzero two-sided feasible kernel direction on that support. Normalising this maximiser gives a p in the defining set of α. Then L_A ≥ α L_F, so (1+L_F)/(1+L_A) ≤ 1/α when α > 0. Equality of the two radii at a given bank occurs exactly if **some** optimal x has one word attaining all positive-support coordinate maxima. To see necessity take an optimiser for A at equality. For sufficiency evaluate that word at x. This co-attainment criterion is a specialisation of Wei and Zhang's common-normal criterion, Theorem 2 in [Adjustability in robust linear optimization](https://doi.org/10.1007/s10107-023-02049-w).

For sharpness fix any admissible p with support S, size s ≤ n. Index the first s memory rows by i in S, duplicating any column as needed. For a small constant c > 0 and 0 < ε ≤ c construct

```text
D_ki = ε + c ( 1[k=i] − p_i + 2 1[k outside S] ).
```

At a rival distribution q the upper envelope is z(q) = ε + c f(q), with f(q) = max_{i in S}(q_i − p_i) + 2q(outside S). If the outside mass t is positive, f ≥ (2−1/s)t > 0. At zero outside mass the maximum of the differences is nonnegative, vanishing only when q=p. Each slot with K rivals realises the prescribed differences d_k by assigning target probability (1+∑d_k)/(K+1) and rival probabilities equal to this minus d_k. The assignments sum to one. For example c ≤ 1/[12(K_max+1)] makes every probability positive, since all differences have absolute value at most 3c.

For any continuous g with g(p) ≥ 0, the maximum over q of εg(q)/(ε+c f(q)) tends to g(p). Evaluate at p for a lower bound. Outside any neighbourhood of p the expression goes uniformly to zero, while inside it the positive part of g is at most g(p) plus arbitrary tolerance by continuity. Apply this to g(q) = qᵀh* and g(q) = H(q). Multiplying numerator and denominator of the radius ratio by ε gives the limiting ratio pᵀh*/H(p), including divergence when H(p)=0. Taking the supremum over p proves the formula even if the infimum defining α is approached only along a sequence. This is a limit at small margins, with no implication of large practical gains.

Equivalently, for each subset S of at most n rival coordinates, take the largest scalar in [0,1] for which a point in the convex hull of the projected words and zero dominates that scalar times h* restricted to S. Take the minimum over subsets. This gives α by separating the point from the closed downward extension of the hull. The separating normal must be nonnegative and may be normalised into p. Vectors with pᵀh* ≤ 0 impose no restriction. This connects to the anchor-cone upper bound of Wei and Zhang, §5. Here the finite row count restricts support and the explicit old-bank construction gives sharpness over the stated probability class. General bounds for adjustability, tight geometric factors and zero-adjustability criteria all predate this work.

### Consequences

For K rivals in one position, with every competing symbol available, H(p) = max_k p_k and pᵀh* = 1. The factor is min(n,K). A direct family with s = min(n,K) has D_ki = ε for k=i or k>s, and zero otherwise, duplicating columns if needed. With 0 < ε ≤ 1/s these are feasible categorical rows. R_F = ε/(s+ε) and R_A = ε/(1+ε).

For two binary positions with exactly one substitution, h is either (1,−1) or (−1,1). Use two columns with diagonal a and off-diagonal 2ε−a, for 0 < ε < a < 1. Then z(p) = ε + (a−ε)|p₁−p₂|. The radii are ε/(1+ε) and a/(1+a). The ratio is unbounded while every entry is a valid categorical difference. Appending a common deterministic stop is harmless. More generally, on L binary positions let the dictionary contain all words with exactly j substitutions, 1 ≤ j ≤ L. H(p) is the maximum of zero and twice the mass of the j largest coordinates minus one. Each coordinate has h* equal to one. With s = min(n,L), the top j mass is minimised by the uniform distribution on s coordinates and equals min(1,j/s). Hence α = max(0, 2 min(1,j/s)−1). This gives a change from a finite to an unbounded ratio at s = 2j. Each position has only one rival. Dependence among the positions matters.

## Exact check

Audited 30 December 2026 after the interval results were known. **All 5,073 exact fractions** fell within the old directed endpoints. The six unassisted synthetic-reader fits and the set of eligible decisions did not change. See the [exact trials](metrics/coattain_trials_001.csv), [summary](metrics/coattain_summary_001.csv) and [reverse digests](metrics/coattain_replay_001.csv).

| Reader | Start | Eligible | Single active rival on chosen F proof | Common atom on chosen proof | Exactly equal | Strict gain | Gain ≥.01 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Simultaneous | 1 | 288 | 278 | 279 | 279 | 9 | 0 |
| Simultaneous | 2 | 251 | 226 | 240 | 242 | 9 | 2 |
| Simultaneous | 3 | 288 | 279 | 280 | 281 | 7 | 0 |
| Sequential | 1 | 288 | 280 | 280 | 280 | 8 | 0 |
| Sequential | 2 | 288 | 270 | 273 | 274 | 14 | 0 |
| Sequential | 3 | 288 | 280 | 282 | 282 | 6 | 0 |
| **Total** | | **1,691** | **1,613** | **1,634** | **1,638** | **53** | **2** |

The selected proof for F used at most two rivals. In four cases no single word maximised every active component of this witness yet A and F were exactly tied. The tie criterion is existential over optimal witnesses. The median strict improvement was .000448879 among 53 positive gains. The largest ratio observed was 1.409173 rounded up to six decimals. The two gains ≥.01 were the same generated spelling on opposite histories. Compared with the vocabulary-free critical fraction there were 920 strict gains for F and 927 for A. These are repeated single read problems, without any implication of a better learned action. No estimate of the probability of a natural adverse input is claimed.

[Integer tableaux](coattain.py) solved 3,970 programs per traversal with at most 12 pivots. The scaled old matrix is built by subtracting exact rational binary32 entries and cancelling the shared positive gain. Each proposed pair of solutions is checked by independent primal inequalities, dual inequalities and equality of their integer objectives on every unreduced constraint. Reusing an F optimum requires explicit co-attainment, after which its dual bounds every word. Otherwise optimise for every word. The six [tests](test_coattain.py) include 180 independent exact vertex enumerations with signed entries and repeated columns allowed, the dimensional construction and arbitrarily small positive old margins. The two [exam](coattain_exam.py) traversals agreed (62.78 seconds together inside the six per-fit loops, excluding imports and grading). The first attempt used the environment without tokenizers and stopped at import, before any measurement. All six readers were replayed on CPU in their original environment.

## Reproduction

For verification without training, run the first two commands. Use the [open reader rebuild](PAPER_STUDIES.md#end-to-end-public-reader-training) including the independent exams first for the remaining three. Require LF source as in the archive. The [regrade](coattain_grade.py) reconstructs the sorted payloads and compares their digests, recomputes joins, directed comparisons and counts. To check LP witnesses, repeat both full examinations against local weights. WORK is the same empty-at-start path used for the reader rebuild. Do not place it inside Git.

```text
python -I -B test_coattain.py
python -I -B coattain_grade.py
python -I -B coattain_exam.py WORK
python -I -B coattain_exam.py WORK --reverse
python -I -B coattain_grade.py --local WORK
```

Each row has three exact rate fractions. `support` counts nonzero coordinates on the chosen F certificate, `matched` counts projected words attaining all of them, and `arg` indexes one adversarial atom in the sorted unique dictionary, starting at zero. `basic` is the support size for the universal bound. The `witness` digest covers the full exact primal and dual integer solutions, objectives and pivot counts. Keep rational columns as text when importing. The numeric spelling margin and the replacement rate have different units.
