# SCORECONE | Exact checks from simultaneous inequalities

[Question and allocation](SCORECONE.md) at [Archive 353](https://github.com/Bosonoo/hybrid-circuit-ai/commit/da9aa1d9d9b7e7ce94c6b0ca21ae72d664197e9a). This follows [SPLITINK](SPLITINK_CHECKS.md). Neither study supplies a test-time decoder. A choice of coefficients made by inspecting correct letters is privileged. Use the original operational outcomes and the original failures irrespective of these scores.

## Rebuild

From this directory, run with isolated Python 3.13.14, optimization off. First check the geometry without any model. The second test uses toy inputs and requires the CPU PyTorch environment for SPLITINK. There is no network access in the programs.

```text
python -I -B test_scorecone.py
python -I -B test_scorecone_data.py
```

To recover every integer normal first reconstruct the parent and child checkpoints as in SPLITINK. The following two commands use those trusted absolute directories and the CPU environment. Omit both for a public check starting from the normal tables. Each E is the cumulative time in this study through the preceding command in seconds rounded upward. Retain 17 GiB free throughout.

```text
python -I -B scorecone_extract.py PARENTS WORK --elapsed E1
python -I -B scorecone_extract.py PARENTS WORK --reverse --elapsed E2
```

The rest needs the Python standard library and the public observations alone. The first command checks witnesses for pair-local free mixtures and attained global counts, without proving maximality. The next two also compute the exact maxima in two traversal orders. The first archive alone uses --write on the forward extract and forward count before checking in the other direction.

```text
python -I -B scorecone_count.py --certificates --elapsed E3
python -I -B scorecone_count.py --elapsed E4
python -I -B scorecone_count.py --reverse --elapsed E5
```

## Tables

* Normal tables are grouped by table, start, course, panel, history j and question q. Codes 0, 1, 2 mean reference, named origin and named redirect. Target is the partner destination for 0 and 2 and the recipient destination for 1. For a fixed q, order the 22 rivals by their zero-based station index after removing target. Columns r0a,r0b,r0c give the first normal. Its entries use the masks 0, 1 and 4 respectively. Multiply by a positive number to recover the direction of the target-minus-rival score differences. Coefficients for distinct rivals may have different units. These columns cannot establish absolute margin sizes.
* Proof records are indexed by ordered slot. Rows 0 to 2 are the three questions of the even history, 3 to 5 the three of its partner, 6 both references (even first), 7 all six. In every case concatenate full blocks of 22 normals. Indices are zero based. For a success the integer vector (x,y,z) has strictly positive dot product with every normal. For a failure the indexed normals multiplied by the positive integer weights sum to the zero vector. Index −1 with zero weight marks unused positions.
* Possible lists the six single tests q0 to q5, the two-reference and six-question tests for all three coefficient families. Ordinary, double and lost preserve eligibility, J5 and J5 lost by the original control A. Raw tests the weights (−1,1,1) exactly with no minimum positive gap. All three families are given their own certificate-independent optimization.
* Best gives the primary and secondary counts. A retains the original threshold and exact uses the same fixed coefficients without a threshold. ref1 asks if both references can be solved with separate vectors, refs shares one vector across them. explicit tests the four explicit decisions separately, single all six separately, local one vector per pair and best one across the entire named subset in that panel. A nonzero vector gives an attaining solution, all-zero indicates no attainable positives. No uniqueness assumption.

## Why this works

A strict separating direction on a finite set scales to give every inequality margin at least one. The [incremental algorithm](scorecone_math.py) keeps a feasible point for the prefix. If a new closed inequality is violated, any solution would connect to the old point through a feasible point on the new boundary. Eliminate one coordinate on that boundary. If the lower-dimensional system is impossible, lift its nonnegative dependence with the new inequality. Its multiplier must be positive, since otherwise evaluating at the previous feasible point would already give a contradiction. Dimension drops at each step. A conflicting constant ends the recursion. This explains the four-row bound in three dimensions. The verifier needs only integer dot products, regardless of how a certificate was found.

For common gains write s=t/(1+t). The score direction is (1−3s,s,s). Strict comparisons in the open unit interval suffice. For different gains divide (1−u−v,u,v) by 1+u+v to use coordinates x=u/(1+u+v), y=v/(1+u+v) and direction (1−2x−2y,x,y). A strict result at zero or tied maximum magnitudes can always be perturbed into the interior of a chart. The free six-chart case fixes one of the coordinates at ±1.

After clipping with each new inequality keep the closure only when some vertex on the preceding polygon is strictly positive. If so, nearby interior points satisfy the new inequality too. Otherwise a linear function cannot be positive anywhere on the polygon. This test also detects zero normals. Each polygon therefore represents exactly its interior for the strict problem. Coplanarity and equality count for no credit by themselves.

On an oriented edge sweep projective combinations of its endpoints. Intersect the parameter interval with each other polygon. If a supporting edge is collinear, test a point strictly inside the first polygon against its inward normal. This determines whether a small inward step also lies on the correct side of the other line. A zero-length contact never adds a vote. Process all tied endpoints together. For completeness take any largest attainable family. Its intersection is full dimensional and bounded on the chart. An edge of the closure has a subinterval in the edge of one of its members. Avoid all isolated crossings in that subinterval. Moving slightly inward remains feasible for every member. Hence the sweep visits the optimum. The algorithm re-intersects those polygons, forms a strict interior point and recounts directly against the original inequalities.

[Tests](test_scorecone.py) also solve all subsets on small problems with the other algorithm. Thin regions, zeros, tied endpoints, duplicate, nested and opposite-facing boundaries are included. Reversing the traversal is a numerical and order check. The original and reverse sweeps share code.

## Loader check

The first invocation stopped before the first case. Its no-gradient context also disabled the ten-update restart verification in the parent loader. Enable gradients only there, on the check copy, then require the final frozen endpoint, no gradients and the archived digests before inference. No measurement or new file had been produced. Include the failed invocation in the running time budget.
