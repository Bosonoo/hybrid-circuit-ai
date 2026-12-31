# ONEANCHOR | A shared intercept for arbitrarily many three-switch comparisons

[Question fixed before the joint recount](ONEANCHOR.md) at [7b88e95e](https://github.com/Bosonoo/hybrid-circuit-ai/commit/7b88e95ea861e3b5e0f44417ee86294caa85cf9b). Here is a finite proof and an application. General results about alternative systems of strict inequalities and flexible linear scoring are prior mathematics. The statements here concern an indexed Boolean design, with strict winners, no ties or missing decisions, and one common intercept. The proof does not assume a numerical upper bound on feasible weights.

## Statement

For each treatment d the observations are the winning labels on the eight masks 0 to 7, bit weights 1, 2 and 4. For each label c, allow a score

```text
b[c] + u[d,c,1] x1 + u[d,c,2] x2 + u[d,c,3] x3 .
```

Different treatments may have independent slopes. All start at one common vector b. At mask zero they must therefore have the same winner R. A no-change treatment with all labels equal to R can use zero slopes. This is equivalent to a multiclass additive score on three categorical inputs evaluated on the three-attribute baseline plus the seven ways of substituting each *one* alternative for a nonempty subset of the inputs. It does not model decisions mixing two different alternatives on one trial.

The following test is necessary and sufficient for a finite collection.

1. Check the common winner and the five [CUBELABEL obstructions](CUBELABEL_PROOF.md) for each treatment separately.
2. Put R above all losing labels and apply the nine comparisons in [the verifier](oneanchor_verify.py), permitting permutations of the three bits that fix zero and injective renamings of the displayed labels. Each comparison adds a directed edge from a higher intercept to a lower one.
3. Accept exactly if this graph has no directed cycle. Different nonadjacent labels may share an intercept. Choosing all losing labels tied works exactly when there is no comparison between losers.

**Two switches.** In this case just one comparison is needed. If the two singleton winners are both p but the double winner is q different from p, require b[p] greater than b[q]. Indeed the double-mask score is the sum of the two singleton scores minus b. Conversely if both singleton winners are p and q differs, put q just below p on both singletons with twice its deficit smaller than the gap b[p] − b[q]. Make the other labels lose by enough. For three identical nonempty winners make all other labels lose by enough. For distinct singleton winners, put the intended double winner at the top or just below it on both relevant singletons. Every other candidate can lose by an arbitrarily large amount on at least one singleton. The singleton scores specify the slopes separately for each treatment. Thus a topological ordering of intercepts suffices when the comparisons are acyclic. Words 0112 and 0221 (same three labels) each work alone and fail together.

## Proof for three switches

Normalize b[R] to zero, write g[c] = −b[c]. Nonroot gaps are strictly positive. Relabel in order of appearance from zero. Unseen labels impose no restriction. In a valid local construction, boost all active labels by the same large constant times the number of switches thrown, and use zero slopes for unseen labels. At zero the root still wins. At every nonzero mask this defeats all absent alternatives. This operation extends local solutions without changing b.

**Projection.** Out of 4,140 possible partitions, 2,674 pass the five-pattern test. Allowing permutations of the switches but no bit flips leaves 557 representatives. For each of these the atlas identifies the full set of possible gaps on its active labels. Besides positivity there are strict inequalities g[i] < g[j] determined by the nine rules. Only four representatives, together accounting for twelve indexed words, require an extra inequality. Here is the complete list of exceptions, including all comparisons between losers.

| Word | Ordered gaps, smaller first | Extra condition |
|---|---|---|
| 00011231 | none | g1 < g2 + g3 |
| 00011234 | 1<4 | g1 < g2 + g3 |
| 01122342 | 1<2, 1<3, 1<4 | g1 + g2 < g3 + g4 |
| 01122345 | 1<2, 1<3, 1<4, 1<5, 2<5 | g1 + g2 < g3 + g4 |

As a result there are three different questions. A fixed b can violate an extra condition even if it respects the comparisons. A specified complete strict ordering obeying the comparisons can always be realized with appropriate spacings. A common b can be selected for all treatments together just by checking acyclicity.

**Necessity.** In each of the nine strings in TRADES, a three-digit term uvw means add the strict victory of v over w at mask u. Repetition is multiplicity. The bit coefficients for each class cancel, leaving a positive multiple of one required difference of original scores. For example, terms 101, 201, 310 sum to b0 − b1, where the digits for labels are local to the three terms. All three labels at masks 1,2,3 must match, but no other winners are required for this argument. The verifier checks every sum, all six orientations, and transitive closure. Each rule has at least one word for which removing it from this list loses a necessary comparison, even with closure. This does not establish minimum length among all possible tests.

The extra inequalities have a common derivation. Suppose a,a,b,b,c,d win in that order at masks 1 through 6. Sum the victories a over c at 1, a over d at 2, b over a at 3, b over c and b over d at 4, c over b at 5 and d over b at 6. Slopes cancel. The result is b[a]+b[b] > b[c]+b[d]. The proof checker uses the actual nonnegative multipliers stored in the atlas for all implications. Each index enumerates masks then losing labels in order from zero, skipping the winner.

**Sufficiency.** Each representative has a strict witness with integer scores. Write its gap vector as h. Given gaps g satisfying the indicated strict constraints, choose a small positive t so g − th satisfies the corresponding weak constraints. It suffices to lift that remainder to scores for which every intended winner weakly wins. Adding t times the strict witness finishes the construction. The checker verifies all slopes by evaluating every winner against every alternative at every vertex.

In the absence of an extra condition, any nonnegative vector satisfying the weak comparisons is a nonnegative sum of its nonzero upper level set indicators. Each is in the weak atlas with integer slopes and a positive denominator. For an exception, change variables to (x,y,z) = (g1,g2,g3) on the first two words or (g2−g1,g3−g1,g4−g1) on the last two, using the remainder gaps. The variables are nonnegative with x at most y+z. Take r = min(x,y) and s = x−r. A decomposition is

```text
r(1,1,0) + s(1,0,1) + (y−r)(0,1,0) + (z−s)(0,0,1).
```

The other independent nonnegative variables are g1 on the last two words, g4−g1 on the second word or g5−g2 on the last. In the original coordinates the unit rays and the four displayed generators all have verified weak lifts. One excluded indicator per exception violates its extra inequality, even after sufficiently small perturbations into strict order. Every absent pairwise relation can be reversed by perturbing a weak lift in the strict direction. Hence the exceptional cones cannot be described by strict order alone.

**Gluing.** Acyclicity permits integer ranks increasing along every edge, starting with the unique root at zero. Set b[c] = 2 to the power minus rank[c], up to common translation and positive scaling. In each exceptional inequality one of the positive intercepts strictly dominates both negative ones by at least a factor of two, and the other positive term is positive. Specifically this is the root in the first two cases and label 1 in the others. So every extra inequality is automatic for this construction. Local lifts now apply simultaneously. Conversely a cycle would require a strictly positive sum of score differences that telescopes to zero. This proves the claim.

## Verification and records

Run Python 3.13 with assertions, in this directory. No third-party module, model or private state is needed. Add `--elapsed S` to each calculation after the first where S is the whole seconds spent so far rounded up. Keep the original two-hour cap and one thread. On the first generation only, use `--write` on the atlas and joint scripts. The normal commands check the published files.

```text
python -I -B oneanchor_verify.py
python -I -B test_oneanchor.py
python -I -B oneanchor_replay.py
python -I -B oneanchor_atlas.py
python -I -B oneanchor_atlas.py --reverse
python -I -B oneanchor_joint.py
python -I -B oneanchor_joint.py --reverse
```

[Atlas construction](oneanchor_atlas.py) uses [integer dictionary pivots](oneanchor_solve.py). The verification path uses neither. It checks 557 strict lifts, 5,958 nonzero weak lifts, 278 order and four other certificates. [Joint calculation](oneanchor_joint.py) records one case per endpoint, history and question. [Replay](oneanchor_replay.py) constructs scores using the recorded ranks and checks every competitor including unseen labels. A per-treatment denominator scales both intercept and slope. Divide it out before identifying the common intercept. The dual checker for cycles is exercised on synthetic examples because none occurred in the paired data. [Tests](test_oneanchor.py) include bad certificates, a three-cycle and a fixed-order example on each exceptional cone.

The atlas, joint and summary files are under metrics with prefix oneanchor. In joint rows the evidence string encodes nonnegative integers as a through w for 0 through 22. For a positive result it lists ranks in original class order. For a local failure it lists the failing treatments, with masks resolved in the earlier [cube certificates](metrics/cubelabel_partitions_001.csv) by the word in order of first occurrence. For a cycle it lists successive labels, a colon, then the donors inducing each edge including return to the start. Levels is the largest losing rank, or −1 for incompatibility. Edges excludes root comparisons and ignores locally impossible treatments. Extra counts occurrences of exceptional words in compatible treatments. Summary extra counts groups with at least one such word.

Of 15,660 TWOINKS groups, 14,087 admit equal losing intercepts and another 1,571 admit ordered intercepts. Only four groups require as many as three losing levels. The two local failures remain. No new cycle and no exceptional word occurred. This tests arbitrary per-group scores on the observed comparisons, not the trained scores, an end-to-end additive model or an unseen combination. No change to any training score or earlier judgment.
